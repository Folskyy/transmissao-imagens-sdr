"""Transmissão e recepção real de imagem via ADALM-PLUTO usando AFSK sobre NBFM."""

import argparse
import threading
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import adi
import iio

from image_codec import compute_metrics, decode_image, encode_image
from framing import build_packets, parse_bitstream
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


def find_pluto_uri() -> str:
    """Localiza automaticamente a URI do ADALM-PLUTO (IP ou USB)."""
    for uri, desc in iio.scan_contexts().items():
        if "PlutoSDR" in desc or "ADALM-PLUTO" in desc:
            return uri
    raise RuntimeError("Nenhum ADALM-PLUTO encontrado via libiio (verifique cabo USB ou iio_info -s).")


def main():
    parser = argparse.ArgumentParser(description="Transmissão/Recepção de imagem no ADALM-PLUTO (AFSK/NBFM).")
    parser.add_argument("--uri", default="auto", help="URI do ADALM-PLUTO ('auto', 'ip:192.168.2.1' ou 'usb:...')")
    parser.add_argument("--freq", type=float, default=915e6, help="Frequência central RF em Hz (padrão: 915 MHz)")
    parser.add_argument("--tx-gain", type=float, default=-20.0, help="Ganho TX em dB (padrão: -20 dB)")
    parser.add_argument("--rx-gain", type=float, default=30.0, help="Ganho RX manual em dB (padrão: 30 dB)")
    parser.add_argument("--image", default=None, help="Caminho da imagem (opcional; gera imagem teste se omitido)")
    parser.add_argument("--rs-nsym", type=int, default=16, help="Bytes de paridade Reed-Solomon (0 desativa FEC)")
    args = parser.parse_args()

    if not (-89.75 <= args.tx_gain <= 0.0):
        parser.error("--tx-gain deve estar entre -89.75 e 0.0 dB (no ADALM-PLUTO o ganho TX é atenuação).")

    width, height, bpp, rows_per_pkt = 64, 64, 4, 2
    payload_size = (width // 2) * rows_per_pkt

    print("[1/5] Codificando imagem e montando pacotes (CRC-32 + Reed-Solomon)...")
    packed_bytes, ref_img = encode_image(args.image, width=width, height=height, bits_per_pixel=bpp)
    tx_bits, total_pkts, _ = build_packets(packed_bytes, payload_size=payload_size, rs_nsym=args.rs_nsym)

    tx_audio = afsk_modulate(tx_bits)
    tx_iq_core = nbfm_modulate(tx_audio)

    # Preenche 0.3s de portadora antes e depois para estabilização dos buffers
    pad = np.ones(int(0.3 * FS_RF), dtype=np.complex64)
    tx_iq = np.concatenate([pad, tx_iq_core, pad])
    tx_scaled = (0.5 * (2**14) * tx_iq).astype(np.complex64)

    chunk_size = 240_000  # 100 ms por buffer a 2.4 MSPS
    # Alinha tamanho total ao múltiplo de chunk_size
    rem = len(tx_scaled) % chunk_size
    if rem:
        tx_scaled = np.concatenate([tx_scaled, np.zeros(chunk_size - rem, dtype=np.complex64)])

    tx_duration_s = len(tx_scaled) / FS_RF
    print(f"      Pacotes: {total_pkts} | Duração estimada no ar: {tx_duration_s:.2f} s")

    uri = find_pluto_uri() if args.uri == "auto" else args.uri
    print(f"[2/5] Configurando ADALM-PLUTO ({uri}) em {args.freq/1e6:.1f} MHz...")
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
    sdr.rx_buffer_size = chunk_size

    rx_chunks: list[np.ndarray] = []
    stop_rx = threading.Event()
    tx_done = threading.Event()

    def rx_worker():
        # Descarta 2 buffers iniciais antigos
        for _ in range(2):
            sdr.rx()
        while not stop_rx.is_set():
            rx_chunks.append(sdr.rx())

    def tx_worker():
        time.sleep(0.25)  # Garante RX já capturando antes de começar TX
        for i in range(0, len(tx_scaled), chunk_size):
            sdr.tx(tx_scaled[i : i + chunk_size])
        tx_done.set()

    print("[3/5] Transmitindo e recebendo ao vivo pelo ar...")
    t_rx = threading.Thread(target=rx_worker, daemon=True)
    t_tx = threading.Thread(target=tx_worker, daemon=True)
    t_rx.start()
    t_tx.start()

    tx_done.wait()
    time.sleep(0.4)  # Margem final para capturar últimos pacotes
    stop_rx.set()
    t_rx.join(timeout=2.0)

    sdr.tx_destroy_buffer()
    rx_iq = np.concatenate(rx_chunks)
    max_adc = float(np.max(np.abs(np.real(rx_iq))))
    print(f"      Amostras capturadas: {len(rx_iq)} | Pico bruto ADC: {max_adc:.0f} / 2048")

    print("[4/5] Demodulando NBFM -> Áudio -> AFSK -> Pacotes...")
    rx_audio = nbfm_demodulate(rx_iq)
    rx_bits, metric, offset = afsk_demodulate(rx_audio)

    packets, stats = parse_bitstream(rx_bits, payload_size=payload_size, rs_nsym=args.rs_nsym)
    rec_img, missing = decode_image(
        packets, total_packets=total_pkts, width=width, height=height, bits_per_pixel=bpp, rows_per_packet=rows_per_pkt
    )
    metrics = compute_metrics(ref_img, rec_img)

    print("[5/5] Resultados da transmissão RF real:")
    print(f"      Pacotes válidos (CRC OK): {stats['crc_ok']} / {total_pkts} (perdidos: {missing})")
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
    axes[1].set_title(f"Recebida via Pluto ({stats['crc_ok']}/{total_pkts} pkts)")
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


if __name__ == "__main__":
    main()
