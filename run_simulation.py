"""Validação completa do pipeline (Imagem -> Framing/FEC -> AFSK -> NBFM -> Canal -> RX)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def simulate_channel(iq: np.ndarray, snr_db: float, cfo_hz: float = 3500.0, fs_rf: int = FS_RF) -> np.ndarray:
    """Aplica desvio de frequência (CFO) e ruído AWGN em banda base complexa."""
    rng = np.random.default_rng(42)
    t = np.arange(len(iq)) / fs_rf
    iq_cfo = iq * np.exp(1j * 2.0 * np.pi * cfo_hz * t)

    sig_power = float(np.mean(np.abs(iq_cfo) ** 2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    sigma = np.sqrt(noise_power / 2.0)
    noise = sigma * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))
    return (iq_cfo + noise).astype(np.complex64)


def run_once(snr_db: float, rs_nsym: int, save_artifacts: bool = False):
    width, height, bpp, rows_per_pkt = 64, 64, 4, 2
    payload_size = (width // 2) * rows_per_pkt  # 64 bytes/pacote

    packed_bytes, ref_img = encode_image(None, width=width, height=height, bits_per_pixel=bpp)
    tx_bits, total_pkts, frame_bytes = build_packets(packed_bytes, payload_size=payload_size, rs_nsym=rs_nsym)

    tx_audio = afsk_modulate(tx_bits)
    tx_iq = nbfm_modulate(tx_audio)

    # Adiciona 50 ms de silêncio antes e depois para simular captura real
    pad = np.zeros(int(0.05 * FS_RF), dtype=np.complex64)
    rx_iq_chan = simulate_channel(np.concatenate([pad, tx_iq, pad]), snr_db=snr_db, cfo_hz=3500.0)

    rx_audio = nbfm_demodulate(rx_iq_chan)
    rx_bits, metric, offset = afsk_demodulate(rx_audio)

    packets, stats = parse_bitstream(rx_bits, payload_size=payload_size, rs_nsym=rs_nsym)
    rec_img, missing = decode_image(
        packets, total_packets=total_pkts, width=width, height=height, bits_per_pixel=bpp, rows_per_packet=rows_per_pkt
    )
    metrics = compute_metrics(ref_img, rec_img)

    print(
        f"[SNR={snr_db:4.1f} dB | RS_nsym={rs_nsym:2d}] "
        f"Pacotes OK: {stats['crc_ok']}/{total_pkts} | "
        f"RS bytes corrigidos: {stats['rs_corrected_bytes']} | "
        f"RS falhas: {stats['rs_fail']} | "
        f"PSNR: {metrics['psnr_db']:.2f} dB"
    )

    if save_artifacts:
        save_wav("sim_tx_audio.wav", tx_audio)
        save_wav("sim_rx_audio.wav", rx_audio)

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].imshow(ref_img, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title("Original (64x64, 4 bits)")
        axes[0].axis("off")

        axes[1].imshow(rec_img, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title(f"Recebida (OK: {stats['crc_ok']}/{total_pkts})")
        axes[1].axis("off")

        # Diagrama de olho do sinal demodulado AFSK
        sps = FS_AUDIO // BAUD_RATE
        eye_len = 2 * sps
        trimmed = metric[offset : offset + 200 * sps]
        for i in range(0, len(trimmed) - eye_len, sps):
            axes[2].plot(trimmed[i : i + eye_len], color="C0", alpha=0.15)
        axes[2].axhline(0, color="r", linestyle="--", linewidth=0.8)
        axes[2].set_title("Diagrama de Olho (Métrica AFSK)")
        axes[2].set_xlabel("Amostras (2 bits)")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("sim_results.png", dpi=150)
        print("Artefatos salvos: sim_tx_audio.wav, sim_rx_audio.wav, sim_results.png")


if __name__ == "__main__":
    print("=== Teste 1: Canal muito ruidoso (-5 dB) SEM FEC vs COM FEC ===")
    run_once(snr_db=-5.0, rs_nsym=0, save_artifacts=False)
    run_once(snr_db=-5.0, rs_nsym=16, save_artifacts=False)

    print("\n=== Teste 2: Canal moderado (+3 dB, CFO +3.5 kHz) COM FEC ===")
    run_once(snr_db=3.0, rs_nsym=16, save_artifacts=True)
