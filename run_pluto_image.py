"""Ensaio de transmissão de imagem AFSK/NBFM com Pluto e recepção via Pluto ou RTL-SDR."""

import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

from framing import CRC_SIZE, HEADER_SIZE, build_packets, parse_bitstream
from image_codec import compute_metrics, decode_image, encode_image
from modem import (
    BAUD_RATE,
    FS_AUDIO,
    FS_RF,
    afsk_demodulate,
    afsk_modulate,
    nbfm_demodulate,
    nbfm_modulate,
    save_wav,
)
from rtl_capture import capture_rtl_iq


WIDTH = 64
HEIGHT = 64
BITS_PER_PIXEL = 4
ROWS_PER_PACKET = 2
PAYLOAD_SIZE = WIDTH * BITS_PER_PIXEL // 8 * ROWS_PER_PACKET
TOTAL_PACKETS = HEIGHT // ROWS_PER_PACKET
CHUNK_SIZE = 240_000  # 100 ms a 2,4 MSPS


def find_pluto_uri() -> str:
    """Localiza automaticamente a URI do ADALM-PLUTO (IP ou USB)."""
    import iio

    for uri, desc in iio.scan_contexts().items():
        if "PlutoSDR" in desc or "ADALM-PLUTO" in desc:
            return uri
    raise RuntimeError("Nenhum ADALM-PLUTO encontrado via libiio (verifique cabo USB ou iio_info -s).")


def prepare_transmission(image_path, rs_nsym):
    packed, reference = encode_image(image_path, WIDTH, HEIGHT, BITS_PER_PIXEL)
    bits, _, _ = build_packets(packed, payload_size=PAYLOAD_SIZE, rs_nsym=rs_nsym)
    audio = afsk_modulate(bits)
    iq = nbfm_modulate(audio)

    # Inclui 0,3 s de portadora antes e depois da imagem e alinha aos buffers do Pluto.
    pad_samples = int(0.3 * FS_RF)
    burst_size = len(iq) + 2 * pad_samples
    buffer_count = (burst_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    scaled = np.zeros(buffer_count * CHUNK_SIZE, dtype=np.complex64)
    amplitude = 0.5 * (2**14)
    scaled[:burst_size] = amplitude
    np.multiply(iq, amplitude, out=scaled[pad_samples : pad_samples + len(iq)])
    return scaled, audio, reference


def connect_pluto(args):
    import adi

    uri = find_pluto_uri() if args.uri == "auto" else args.uri
    print(f"Configurando ADALM-PLUTO ({uri}) em {args.freq / 1e6:.3f} MHz, modo {args.mode}.", flush=True)
    sdr = adi.Pluto(uri)
    sdr.sample_rate = FS_RF

    if args.mode in ("loopback", "tx"):
        sdr.tx_lo = int(args.freq)
        sdr.tx_rf_bandwidth = 1_000_000
        sdr.tx_hardwaregain_chan0 = args.tx_gain
        sdr.tx_cyclic_buffer = False

    if args.mode in ("loopback", "rx"):
        sdr.rx_lo = int(args.freq)
        sdr.rx_rf_bandwidth = 1_000_000
        sdr.rx_gain_control_mode_chan0 = "manual"
        sdr.rx_hardwaregain_chan0 = args.rx_gain
        sdr.rx_buffer_size = CHUNK_SIZE

    return sdr


def transmit(sdr, iq):
    for start in range(0, len(iq), CHUNK_SIZE):
        sdr.tx(iq[start : start + CHUNK_SIZE])
    time.sleep(0.4)  # Mantém o buffer aberto enquanto o Pluto emite os últimos blocos.


def capture_image(sdr, seconds):
    block_count = math.ceil(seconds * FS_RF / CHUNK_SIZE)
    iq = np.empty(block_count * CHUNK_SIZE, dtype=np.complex64)
    try:
        sdr.rx()
        sdr.rx()
        print(f"RX pronto. Envie uma imagem agora. Janela de {len(iq) / FS_RF:.1f} s.", flush=True)
        for start in range(0, len(iq), CHUNK_SIZE):
            iq[start : start + CHUNK_SIZE] = sdr.rx()
    finally:
        sdr.rx_destroy_buffer()
    return iq


def recover_image_packets(audio, rs_nsym):
    bits, metric, best_offset = afsk_demodulate(audio)
    options = {"payload_size": PAYLOAD_SIZE, "rs_nsym": rs_nsym, "expected_total": TOTAL_PACKETS}
    packets, _ = parse_bitstream(bits, **options)

    # Cada quadro pode estar melhor alinhado em uma fase diferente com relógios independentes.
    samples_per_bit = FS_AUDIO // BAUD_RATE
    for offset in range(samples_per_bit):
        if len(packets) == TOTAL_PACKETS:
            break
        if offset == best_offset:
            continue
        candidate_bits = (metric[offset::samples_per_bit] > 0).astype(np.uint8)
        recovered, _ = parse_bitstream(candidate_bits, **options)
        for sequence, payload in recovered.items():
            packets.setdefault(sequence, payload)
    return packets


def describe_rx_spectrum(iq, frequency_hz):
    """Compara trechos do espectro da captura com o primeiro bloco, anterior ao envio."""
    fft_size = 16_384
    averages = 4
    span_hz = 70_000
    offsets = np.fft.fftfreq(fft_size, d=1 / FS_RF)
    search_band = np.abs(offsets) <= span_hz
    window = np.hanning(fft_size)
    samples_needed = averages * fft_size
    if len(iq) < samples_needed + CHUNK_SIZE:
        print("Janela curta demais para comparar a potência de RF ao longo do tempo.")
        return

    def spectrum(start):
        windows = iq[start : start + samples_needed].reshape(averages, fft_size)
        return np.mean(np.abs(np.fft.fft(windows * window, axis=1)) ** 2, axis=0)[search_band]

    initial = spectrum(0)
    strongest = initial
    strongest_start = 0
    initial_power = initial.sum()
    strongest_power = initial_power
    for start in range(CHUNK_SIZE, len(iq) - samples_needed + 1, CHUNK_SIZE):
        current = spectrum(start)
        power = current.sum()
        if power > strongest_power:
            strongest, strongest_start, strongest_power = current, start, power

    floor = np.finfo(float).tiny
    rise_db = 10 * (np.log10(max(strongest_power, floor)) - np.log10(max(initial_power, floor)))
    peak_offset = offsets[search_band][np.argmax(strongest - initial)]
    print(f"RF em ±{span_hz / 1000:g} kHz: potência máxima {rise_db:+.1f} dB em relação ao início "
          f"(t = {strongest_start / FS_RF:.1f} s).")
    if strongest_power > initial_power:
        print(f"Maior aumento espectral nessa janela: {(frequency_hz + peak_offset) / 1e6:.6f} MHz "
              f"({peak_offset / 1000:+.1f} kHz do centro).")


def receive_trial(args):
    if args.rx_device == "rtl-sdr":
        iq = capture_rtl_iq(
            int(args.freq), args.capture_seconds, CHUNK_SIZE,
            device=args.rtl_device, gain_db=args.rx_gain, ppm=args.rtl_ppm,
            executable=args.rtl_exe,
        )
    else:
        iq = capture_image(connect_pluto(args), args.capture_seconds)
    capture_seconds = len(iq) / FS_RF
    if args.rx_diagnostics:
        describe_rx_spectrum(iq, args.freq)
    audio = nbfm_demodulate(iq)
    del iq
    packets = recover_image_packets(audio, args.rs_nsym)
    image, missing = decode_image(packets, TOTAL_PACKETS, WIDTH, HEIGHT, BITS_PER_PIXEL, ROWS_PER_PACKET)
    received = TOTAL_PACKETS - missing
    loss_pct = 100 * missing / TOTAL_PACKETS
    if args.distance_m is not None:
        print(f"Distância informada: {args.distance_m:g} m")
    print(f"Pacotes válidos únicos: {received}/{TOTAL_PACKETS} | Perdidos: {missing} ({loss_pct:.2f}%)")

    Image.fromarray(image).save(args.rx_image)
    print(f"Imagem reconstruída: {args.rx_image}")
    if args.csv is not None:
        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "distance_m": args.distance_m,
            "frequency_hz": int(args.freq),
            "rx_gain_db": args.rx_gain,
            "rs_nsym": args.rs_nsym,
            "capture_seconds": round(capture_seconds, 3),
            "expected_packets": TOTAL_PACKETS,
            "received_packets": received,
            "lost_packets": missing,
            "packet_loss_pct": round(loss_pct, 3),
        }
        with args.csv.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(result))
            if csv_file.tell() == 0:
                writer.writeheader()
            writer.writerow(result)
        print(f"Resultado registrado em {args.csv}")


def run_loopback(sdr, tx_scaled, tx_audio, ref_img, rs_nsym):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rx_chunks: list[np.ndarray] = []
    rx_errors: list[Exception] = []
    stop_rx = threading.Event()

    def rx_worker():
        try:
            # Descarta os dois primeiros buffers antes da captura.
            sdr.rx()
            sdr.rx()
            while not stop_rx.is_set():
                rx_chunks.append(sdr.rx())
        except Exception as error:
            rx_errors.append(error)

    print("[3/5] Transmitindo e recebendo ao vivo pelo ar...")
    t_rx = threading.Thread(target=rx_worker, daemon=True)
    t_rx.start()
    try:
        time.sleep(0.25)  # Dá tempo para o RX começar antes do TX.
        transmit(sdr, tx_scaled)
    finally:
        stop_rx.set()
        t_rx.join(timeout=2.0)
        sdr.tx_destroy_buffer()
    if t_rx.is_alive():
        raise RuntimeError("O rádio não concluiu a leitura do último buffer RX.")
    sdr.rx_destroy_buffer()
    if rx_errors:
        raise RuntimeError("Falha na captura de loopback.") from rx_errors[0]
    if not rx_chunks:
        raise RuntimeError("A captura de loopback não retornou amostras.")

    rx_iq = np.concatenate(rx_chunks)
    max_adc = float(np.max(np.abs(np.real(rx_iq))))
    print(f"      Amostras capturadas: {len(rx_iq)} | Pico bruto ADC: {max_adc:.0f} / 2048")

    print("[4/5] Demodulando NBFM -> Áudio -> AFSK -> Pacotes...")
    rx_audio = nbfm_demodulate(rx_iq)
    rx_bits, metric, _ = afsk_demodulate(rx_audio)

    packets, stats = parse_bitstream(
        rx_bits, payload_size=PAYLOAD_SIZE, rs_nsym=rs_nsym, expected_total=TOTAL_PACKETS
    )
    rec_img, missing = decode_image(packets, TOTAL_PACKETS, WIDTH, HEIGHT, BITS_PER_PIXEL, ROWS_PER_PACKET)
    metrics = compute_metrics(ref_img, rec_img)

    print("[5/5] Resultados da transmissão RF real:")
    print(f"      Pacotes válidos (CRC OK): {TOTAL_PACKETS - missing} / {TOTAL_PACKETS} (perdidos: {missing})")
    print(f"      Bytes corrigidos por RS:  {stats['rs_corrected_bytes']}")
    print(f"      Falhas RS / CRC:          {stats['rs_fail']} / {stats['crc_fail']}")
    print(f"      PSNR da imagem:           {metrics['psnr_db']:.2f} dB (MSE={metrics['mse']:.2f})")

    save_wav("pluto_tx_audio.wav", tx_audio)
    save_wav("pluto_rx_audio.wav", rx_audio)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(ref_img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original (64x64, 4 bits)")
    axes[0].axis("off")

    axes[1].imshow(rec_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Recebida via Pluto ({TOTAL_PACKETS - missing}/{TOTAL_PACKETS} pkts)")
    axes[1].axis("off")

    sps = FS_AUDIO // BAUD_RATE
    eye_len = 2 * sps
    mid = len(metric) // 2
    trimmed = metric[mid : mid + 200 * sps]
    for i in range(0, len(trimmed) - eye_len, sps):
        axes[2].plot(trimmed[i : i + eye_len], color="C0", alpha=0.15)
    axes[2].axhline(0, color="r", linestyle="--", linewidth=0.8)
    axes[2].set_title("Diagrama de Olho (RX Real)")
    axes[2].set_xlabel("Amostras (2 bits)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("pluto_results.png", dpi=150)
    print("      Artefatos salvos: pluto_tx_audio.wav, pluto_rx_audio.wav, pluto_results.png")


def main(role=None):
    descriptions = {
        None: "Transmissão e recepção de imagem AFSK/NBFM.",
        "tx": "Envie uma imagem pelo transmissor ADALM-PLUTO.",
        "rx": "Capture e reconstrua uma imagem com o receptor RTL-SDR.",
    }
    parser = argparse.ArgumentParser(description=descriptions[role])
    if role is None:
        parser.add_argument("--mode", choices=("loopback", "tx", "rx"), default="loopback",
                            help="Loopback em um Pluto (padrão), somente transmissão ou somente recepção")
        parser.add_argument("--rx-device", choices=("pluto", "rtl-sdr"), default="pluto",
                            help="Hardware do receptor no modo rx (padrão: pluto)")
    else:
        parser.set_defaults(mode=role, rx_device="rtl-sdr" if role == "rx" else "pluto")
    parser.add_argument("--freq", type=float, default=915e6, help="Frequência central em Hz (padrão: 915 MHz)")
    parser.add_argument("--rs-nsym", type=int, default=16, help="Bytes de paridade Reed-Solomon (0 desativa FEC)")
    if role != "rx":
        parser.add_argument("--uri", default="auto", help="URI do Pluto ('auto', 'ip:192.168.2.1' ou 'usb:...')")
        parser.add_argument("--image", help="Imagem de entrada. Gera uma imagem de teste se omitida")
        parser.add_argument("--tx-gain", type=float, default=-20.0, help="Ganho TX em dB (padrão: -20 dB)")
    if role != "tx":
        parser.add_argument("--rtl-device", default="0", help="Índice ou número de série do RTL-SDR")
        parser.add_argument("--rtl-ppm", type=int, default=0, help="Correção do oscilador do RTL-SDR em ppm")
        parser.add_argument("--rtl-exe", help="Caminho do rtl_sdr.exe no Windows ou do rtl_sdr no Linux")
        parser.add_argument("--rx-gain", type=float, default=30.0,
                            help="Ganho RX solicitado em dB (padrão: 30 dB, 0 = automático no RTL-SDR)")
        parser.add_argument("--capture-seconds", type=float, default=20.0, help="Janela no modo rx (padrão: 20 s)")
        parser.add_argument("--distance-m", type=float, help="Distância medida entre as antenas, em metros (modo rx)")
        parser.add_argument("--rx-image", type=Path, default=Path("pluto_rx_image.png"),
                            help="Caminho da imagem reconstruída no modo rx")
        parser.add_argument("--csv", type=Path, help="CSV ao qual será acrescentado o resultado (modo rx)")
        parser.add_argument("--rx-diagnostics", action="store_true", help="Mostra a variação de potência perto da frequência do enlace")
    args = parser.parse_args()

    if not math.isfinite(args.freq) or args.freq <= 0:
        parser.error("--freq deve ser uma frequência positiva em Hz.")
    if args.mode != "rx" and not -89.75 <= args.tx_gain <= 0.0:
        parser.error("--tx-gain deve estar entre -89.75 e 0.0 dB.")
    if args.mode != "tx" and not math.isfinite(args.rx_gain):
        parser.error("--rx-gain deve ser um número finito.")
    max_parity = 255 - HEADER_SIZE - PAYLOAD_SIZE - CRC_SIZE
    if not 0 <= args.rs_nsym <= max_parity:
        parser.error(f"--rs-nsym deve estar entre 0 e {max_parity}.")
    if args.rx_device == "rtl-sdr" and args.mode != "rx":
        parser.error("--rx-device rtl-sdr requer --mode rx.")
    if args.mode == "rx":
        if not math.isfinite(args.capture_seconds) or args.capture_seconds <= 0:
            parser.error("--capture-seconds deve ser positivo.")
        if args.distance_m is not None and (not math.isfinite(args.distance_m) or args.distance_m < 0):
            parser.error("--distance-m deve ser não negativo.")
        if args.csv is not None and args.csv.resolve() == args.rx_image.resolve():
            parser.error("--csv e --rx-image precisam apontar para arquivos diferentes.")
        try:
            receive_trial(args)
        except (OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f"Falha no ensaio de recepção: {error}\n")
        return

    print("[1/5] Codificando imagem e montando pacotes (CRC-32 + Reed-Solomon)...")
    tx_scaled, tx_audio, ref_img = prepare_transmission(args.image, args.rs_nsym)
    print(f"      Pacotes: {TOTAL_PACKETS} | Duração estimada no ar: {len(tx_scaled) / FS_RF:.2f} s")
    sdr = connect_pluto(args)

    if args.mode == "tx":
        try:
            print("Transmitindo uma imagem...", flush=True)
            transmit(sdr, tx_scaled)
        finally:
            sdr.tx_destroy_buffer()
        print(f"Transmissão concluída. Quadros enviados: {TOTAL_PACKETS}.")
    else:
        run_loopback(sdr, tx_scaled, tx_audio, ref_img, args.rs_nsym)


if __name__ == "__main__":
    main()
