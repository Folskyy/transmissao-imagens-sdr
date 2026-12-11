"""Ensaio de imagem na resolução original via TX e RX do mesmo ADALM-PLUTO."""

import argparse
import math
from pathlib import Path
import threading
import time
import wave

import numpy as np
from PIL import Image

from framing import CRC_SIZE, HEADER_SIZE, PREAMBLE_BYTES, SYNC_WORD_BYTES, build_packets, parse_bitstream
from image_codec import compute_metrics, generate_test_image, pack_gray_indices, restore_gray_pixels
from modem import BAUD_RATE, FS_AUDIO, FS_RF, afsk_demodulate, afsk_modulate, nbfm_demodulate, nbfm_modulate
from preparar_imagem import niveis_de_cinza, quantizar


PAYLOAD_SIZE = 64
PACKETS_PER_BURST = 16
GAP_BITS = 16
CHUNK_SIZE = 240_000  # 100 ms a 2,4 MSPS.
PAD_SAMPLES = int(0.3 * FS_RF)
TX_AMPLITUDE = 0.5 * (2**14)


def find_pluto_uri() -> str:
    """Localiza automaticamente a URI do ADALM-PLUTO (IP ou USB)."""
    import iio

    for uri, desc in iio.scan_contexts().items():
        if "PlutoSDR" in desc or "ADALM-PLUTO" in desc:
            return uri
    raise RuntimeError("Nenhum ADALM-PLUTO encontrado via libiio (verifique cabo USB ou iio_info -s).")


def connect_pluto(args):
    import adi

    uri = find_pluto_uri() if args.uri == "auto" else args.uri
    print(f"Configurando ADALM-PLUTO ({uri}) em {args.freq / 1e6:.3f} MHz.", flush=True)
    sdr = adi.Pluto(uri)
    sdr.sample_rate = FS_RF
    sdr.tx_lo = int(args.freq)
    sdr.tx_rf_bandwidth = 1_000_000
    sdr.tx_hardwaregain_chan0 = args.tx_gain
    sdr.tx_cyclic_buffer = False

    sdr.rx_lo = int(args.freq)
    sdr.rx_rf_bandwidth = 1_000_000
    sdr.rx_gain_control_mode_chan0 = "manual"
    sdr.rx_hardwaregain_chan0 = args.rx_gain
    sdr.rx_buffer_size = CHUNK_SIZE

    return sdr


def aligned_burst_size(core_samples):
    return math.ceil((core_samples + 2 * PAD_SAMPLES) / CHUNK_SIZE) * CHUNK_SIZE


def exchange_burst(sdr, samples):
    """Transmite e captura uma rajada em uma única sessão do Pluto."""
    chunks = []
    errors = []
    ready = threading.Event()
    stop = threading.Event()

    def capture():
        try:
            for _ in range(2):
                sdr.rx()
            ready.set()
            while not stop.is_set():
                chunks.append(np.asarray(sdr.rx(), dtype=np.complex64))
        except Exception as error:
            errors.append(error)
        finally:
            ready.set()

    thread = threading.Thread(target=capture, daemon=True)
    thread.start()
    try:
        if not ready.wait(timeout=5.0):
            raise RuntimeError("O receptor do Pluto não iniciou a captura.")
        for start in range(0, len(samples), CHUNK_SIZE):
            if errors:
                raise RuntimeError("Falha na captura do Pluto.") from errors[0]
            sdr.tx(samples[start : start + CHUNK_SIZE])
        time.sleep(0.4)  # Mantém o buffer TX enquanto o rádio emite as últimas amostras.
    finally:
        stop.set()
        thread.join(timeout=5.0)
        sdr.tx_destroy_buffer()
        if not thread.is_alive():
            sdr.rx_destroy_buffer()

    if thread.is_alive():
        raise RuntimeError("O receptor do Pluto não encerrou a leitura USB.")
    if errors:
        raise RuntimeError("Falha na captura do Pluto.") from errors[0]
    if not chunks:
        raise RuntimeError("O Pluto não retornou amostras.")
    return np.concatenate(chunks)


def measure_burst(sdr, bitstream, rs_nsym):
    tx_audio = afsk_modulate(bitstream)
    core = nbfm_modulate(tx_audio)
    core_end = PAD_SAMPLES + len(core)
    samples = np.zeros(aligned_burst_size(len(core)), dtype=np.complex64)
    samples[:core_end + PAD_SAMPLES] = TX_AMPLITUDE
    np.multiply(core, TX_AMPLITUDE, out=samples[PAD_SAMPLES:core_end])
    del core

    rx_iq = exchange_burst(sdr, samples)
    del samples
    rx_audio = nbfm_demodulate(rx_iq)
    del rx_iq
    bits, metric, offset = afsk_demodulate(rx_audio)
    packets, _ = parse_bitstream(bits, payload_size=PAYLOAD_SIZE, rs_nsym=rs_nsym)
    return packets, tx_audio, rx_audio, metric, offset


def append_audio(output, audio):
    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:
        audio = audio / peak
    output.writeframesraw((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())


def save_comparison(reference, received, valid_packets, total_packets, eye_metric):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height, width = reference.shape
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(reference, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Referência quantizada ({width} × {height})")
    axes[0].axis("off")
    axes[1].imshow(received, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Recebida via Pluto ({valid_packets}/{total_packets} pacotes)")
    axes[1].axis("off")

    samples_per_bit = FS_AUDIO // BAUD_RATE
    eye_length = 2 * samples_per_bit
    for i in range(0, len(eye_metric) - eye_length, samples_per_bit):
        axes[2].plot(eye_metric[i : i + eye_length], color="C0", alpha=0.15)
    axes[2].axhline(0, color="r", linestyle="--", linewidth=0.8)
    axes[2].set_title("Diagrama de olho (primeira rajada)")
    axes[2].set_xlabel("Amostras (2 bits)")
    axes[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("pluto_results.png", dpi=150)
    plt.close(fig)


def run_trial(args, reference):
    tones = np.asarray(niveis_de_cinza(args.niveis), dtype=np.uint8)
    bits_per_pixel = (args.niveis - 1).bit_length()
    pixels_per_packet = PAYLOAD_SIZE * 8 // bits_per_pixel
    pixels_per_burst = PACKETS_PER_BURST * pixels_per_packet
    original_pixels = reference.ravel()
    received_pixels = np.empty_like(original_pixels)
    total_packets = math.ceil(original_pixels.size / pixels_per_packet)
    burst_count = math.ceil(total_packets / PACKETS_PER_BURST)
    frame_bytes = len(PREAMBLE_BYTES) + len(SYNC_WORD_BYTES) + HEADER_SIZE + PAYLOAD_SIZE + CRC_SIZE + args.rs_nsym
    packet_samples = (8 * frame_bytes + GAP_BITS) * (FS_RF // BAUD_RATE)
    full_bursts, tail_packets = divmod(total_packets, PACKETS_PER_BURST)
    total_samples = full_bursts * aligned_burst_size(PACKETS_PER_BURST * packet_samples)
    if tail_packets:
        total_samples += aligned_burst_size(tail_packets * packet_samples)

    height, width = reference.shape
    print(f"{width} × {height} pixels | até {args.niveis} tons | {bits_per_pixel} bits/pixel.", flush=True)
    print(f"{total_packets} pacotes em {burst_count} rajadas. Tempo estimado no ar: {total_samples / FS_RF:.1f} s.", flush=True)
    sdr = connect_pluto(args)
    valid_packets = 0
    eye_metric = None
    with wave.open("pluto_tx_audio.wav", "wb") as tx_wav, wave.open("pluto_rx_audio.wav", "wb") as rx_wav:
        for output in (tx_wav, rx_wav):
            output.setparams((1, 2, FS_AUDIO, 0, "NONE", "not compressed"))

        for number, start in enumerate(range(0, original_pixels.size, pixels_per_burst), start=1):
            pixels = original_pixels[start : start + pixels_per_burst]
            indices = np.searchsorted(tones, pixels).astype(np.uint8)
            packed = pack_gray_indices(indices, bits_per_pixel, PAYLOAD_SIZE)
            bits, count, _ = build_packets(packed, payload_size=PAYLOAD_SIZE, rs_nsym=args.rs_nsym, gap_bits=GAP_BITS)
            packets, tx_audio, rx_audio, metric, offset = measure_burst(sdr, bits, args.rs_nsym)
            restored, valid = restore_gray_pixels(packets, pixels.size, tones, PAYLOAD_SIZE)
            received_pixels[start : start + pixels.size] = restored
            valid_packets += valid
            print(f"Rajada {number}/{burst_count} | {valid}/{count} pacotes válidos.", flush=True)

            append_audio(tx_wav, tx_audio)
            append_audio(rx_wav, rx_audio)
            if eye_metric is None:
                samples_per_bit = FS_AUDIO // BAUD_RATE
                center = (len(metric) // 2 // samples_per_bit) * samples_per_bit + offset
                eye_metric = metric[center : center + 200 * samples_per_bit].copy()

    received = received_pixels.reshape(reference.shape)
    Image.fromarray(received).save(args.saida, format="PNG")
    metrics = compute_metrics(reference, received)
    loss = 100 * (total_packets - valid_packets) / total_packets
    print(f"Pacotes válidos: {valid_packets}/{total_packets} | Perda: {loss:.2f}%")
    print(f"PSNR: {metrics['psnr_db']:.2f} dB | MSE: {metrics['mse']:.2f}")
    print(f"Imagem recebida: {args.saida}")
    save_comparison(reference, received, valid_packets, total_packets, eye_metric)


def main():
    parser = argparse.ArgumentParser(description="Transmite e recebe uma imagem no mesmo ADALM-PLUTO.")
    parser.add_argument("--uri", default="auto", help="URI do Pluto ('auto', 'ip:192.168.2.1' ou 'usb:...')")
    parser.add_argument("--freq", type=float, default=915e6, help="Frequência central em Hz (padrão: 915 MHz)")
    parser.add_argument("--tx-gain", type=float, default=-20.0, help="Ganho TX em dB (padrão: -20 dB)")
    parser.add_argument("--rx-gain", type=float, default=30.0, help="Ganho RX manual em dB (padrão: 30 dB)")
    parser.add_argument("--image", type=Path, help="Imagem de entrada (padrão: imagem de teste 64 × 64)")
    parser.add_argument("--niveis", type=int, default=16, help="Número de tons entre 2 e 256 (padrão: 16)")
    parser.add_argument("--saida", type=Path, default=Path("pluto_recebida.png"), help="PNG recebido")
    parser.add_argument("--rs-nsym", type=int, default=16, help="Bytes de paridade Reed-Solomon (0 desativa FEC)")
    args = parser.parse_args()

    if not math.isfinite(args.freq) or args.freq <= 0:
        parser.error("--freq deve ser uma frequência positiva em Hz.")
    if not -89.75 <= args.tx_gain <= 0 or not math.isfinite(args.rx_gain):
        parser.error("Informe ganhos finitos. --tx-gain deve estar entre -89.75 e 0 dB.")
    if not 2 <= args.niveis <= 256:
        parser.error("--niveis deve estar entre 2 e 256.")
    if not 0 <= args.rs_nsym <= 255 - HEADER_SIZE - PAYLOAD_SIZE - CRC_SIZE:
        parser.error("--rs-nsym fora do intervalo permitido para a carga útil de 64 bytes.")
    if args.saida.suffix.lower() != ".png":
        parser.error("Informe uma saída .png.")

    artefacts = [Path("pluto_results.png"), Path("pluto_tx_audio.wav"), Path("pluto_rx_audio.wav"), args.saida]
    paths = [output.resolve() for output in artefacts]
    if len(set(paths)) != len(paths):
        parser.error("--saida deve ser diferente dos demais artefatos do ensaio.")
    if args.image is not None and args.image.resolve() in paths:
        parser.error("Escolha caminhos de saída diferentes da imagem de entrada.")

    try:
        if args.image is None:
            reference = np.asarray(quantizar(generate_test_image(), args.niveis), dtype=np.uint8)
        else:
            with Image.open(args.image) as image:
                reference = np.asarray(quantizar(image, args.niveis), dtype=np.uint8)
        run_trial(args, reference)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Falha no ensaio com o Pluto: {error}\n")


if __name__ == "__main__":
    main()
