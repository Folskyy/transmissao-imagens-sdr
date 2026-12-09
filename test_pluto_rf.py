"""Teste inicial de RF (Tx -> Rx no ar) usando o mesmo ADALM-PLUTO."""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import adi
import iio


SAMPLE_RATE = 2_400_000      # 2.4 MSPS (suportado nativamente pelo AD9363/AD9364)
CENTER_FREQ = 915_000_000    # 915 MHz (banda ISM, menos congestionada que 2.4 GHz)
TONE_FREQ = 100_000          # Tom de teste de +100 kHz em banda base
N_TX = 24_000                # 10 ms de buffer cíclico (número inteiro de ciclos de 100 kHz)
N_RX = 32_768


def find_pluto_uri() -> str:
    """Localiza automaticamente a URI do ADALM-PLUTO (IP ou USB)."""
    for uri, desc in iio.scan_contexts().items():
        if "PlutoSDR" in desc or "ADALM-PLUTO" in desc:
            return uri
    raise RuntimeError("Nenhum ADALM-PLUTO encontrado via libiio (verifique cabo USB ou iio_info -s).")


def main():
    uri = find_pluto_uri()
    print(f"Conectando em: {uri}")
    sdr = adi.Pluto(uri)
    sdr.sample_rate = SAMPLE_RATE

    # Configuração do transmissor
    sdr.tx_lo = CENTER_FREQ
    sdr.tx_rf_bandwidth = 1_000_000
    sdr.tx_hardwaregain_chan0 = -20  # Ganho conservador (antenas lado a lado)
    sdr.tx_cyclic_buffer = True

    # Configuração do receptor
    sdr.rx_lo = CENTER_FREQ
    sdr.rx_rf_bandwidth = 1_000_000
    sdr.rx_gain_control_mode_chan0 = "manual"
    sdr.rx_hardwaregain_chan0 = 30
    sdr.rx_buffer_size = N_RX

    # Gera senoide complexa exp(j * 2*pi*f*t) com amplitude segura (~0.5 do fundo de escala)
    t = np.arange(N_TX) / SAMPLE_RATE
    tx_signal = 0.5 * (2**14) * np.exp(1j * 2 * np.pi * TONE_FREQ * t)

    print(f"Transmitindo tom de +{TONE_FREQ/1e3:.1f} kHz em {CENTER_FREQ/1e6:.1f} MHz...")
    sdr.tx(tx_signal)
    time.sleep(0.3)  # Aguarda estabilização do PLL/buffers

    # Descarta os primeiros buffers (podem conter amostras antigas)
    for _ in range(3):
        rx_samples = sdr.rx()

    sdr.tx_destroy_buffer()

    # Análise espectral (FFT com janela de Hann)
    window = np.hanning(len(rx_samples))
    rx_norm = rx_samples / (2**11)  # Normaliza ADC de 12 bits (~[-1, 1])
    spectrum = np.fft.fftshift(np.fft.fft(rx_norm * window))
    freqs = np.fft.fftshift(np.fft.fftfreq(len(rx_samples), d=1 / SAMPLE_RATE))

    mag_db = 20 * np.log10(np.abs(spectrum) / np.sum(window) + 1e-12)

    peak_idx = int(np.argmax(mag_db))
    peak_freq = freqs[peak_idx]
    peak_db = mag_db[peak_idx]

    # Mede piso de ruído excluindo ±20 kHz ao redor do pico e do DC
    mask_noise = (np.abs(freqs - peak_freq) > 20_000) & (np.abs(freqs) > 20_000)
    noise_floor_db = float(np.median(mag_db[mask_noise]))
    snr_db = peak_db - noise_floor_db

    max_adc = float(np.max(np.abs(np.real(rx_samples))))
    print(f"Pico detectado em: {peak_freq/1e3:+.2f} kHz (esperado: +{TONE_FREQ/1e3:.1f} kHz)")
    print(f"Potência do pico:  {peak_db:.2f} dBFS")
    print(f"Piso de ruído:     {noise_floor_db:.2f} dBFS")
    print(f"SNR medida:        {snr_db:.2f} dB")
    print(f"Pico bruto ADC:    {max_adc:.0f} / 2048")

    # Salva gráfico do espectro
    plt.figure(figsize=(10, 4.5))
    plt.plot(freqs / 1e3, mag_db, linewidth=1.0)
    plt.axvline(TONE_FREQ / 1e3, color="r", linestyle="--", alpha=0.6, label="Esperado (+100 kHz)")
    plt.title(f"Espectro RX no ADALM-PLUTO ({CENTER_FREQ/1e6:.0f} MHz) — SNR ≈ {snr_db:.1f} dB")
    plt.xlabel("Frequência em banda base (kHz)")
    plt.ylabel("Magnitude (dBFS)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("test_pluto_rf_spectrum.png", dpi=150)
    print("Gráfico salvo em: test_pluto_rf_spectrum.png")


if __name__ == "__main__":
    main()
