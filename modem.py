"""Modulador e demodulador AFSK sobre NBFM em Python puro (NumPy/SciPy)."""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, resample_poly, sosfilt


FS_AUDIO = 48_000
FS_RF = 2_400_000
BAUD_RATE = 2400
F_MARK = 2400.0   # Bit 1
F_SPACE = 4800.0  # Bit 0
NBFM_DEV = 10_000.0


def afsk_modulate(
    bits: np.ndarray,
    fs_audio: int = FS_AUDIO,
    baud_rate: int = BAUD_RATE,
    f1: float = F_MARK,
    f0: float = F_SPACE,
) -> np.ndarray:
    """Modula bits em áudio AFSK de fase contínua (CPFSK em banda de áudio)."""
    sps = fs_audio // baud_rate
    freqs = np.where(np.repeat(bits.astype(np.uint8), sps) == 1, f1, f0)
    phase = np.cumsum(2.0 * np.pi * freqs / fs_audio)
    return (0.8 * np.sin(phase)).astype(np.float32)


def afsk_demodulate(
    audio: np.ndarray,
    fs_audio: int = FS_AUDIO,
    baud_rate: int = BAUD_RATE,
    f1: float = F_MARK,
    f0: float = F_SPACE,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Demodula áudio AFSK via correlator em quadratura e recuperação de tempo de símbolo."""
    sps = fs_audio // baud_rate

    # Filtro passa-banda para isolar os tons AFSK e remover DC/ruído fora da faixa
    low = max(200.0, min(f1, f0) * 0.45)
    high = min(fs_audio * 0.45, max(f1, f0) * 1.45)
    sos = butter(4, [low, high], btype="bandpass", fs=fs_audio, output="sos")
    filtered = sosfilt(sos, audio.astype(np.float64))

    # Correlatores casados em quadratura sobre 1 período de bit (sps amostras)
    m = np.arange(sps)
    h1 = np.exp(-1j * 2.0 * np.pi * f1 * m / fs_audio) / sps
    h0 = np.exp(-1j * 2.0 * np.pi * f0 * m / fs_audio) / sps

    e1 = np.abs(lfilter(h1, 1.0, filtered))
    e0 = np.abs(lfilter(h0, 1.0, filtered))
    metric = e1 - e0

    # Escolhe a fase de amostragem (0..sps-1) com maior abertura média do diagrama de olho
    scores = [np.mean(np.abs(metric[k::sps])) for k in range(sps)]
    best_offset = int(np.argmax(scores))

    bits = (metric[best_offset::sps] > 0.0).astype(np.uint8)
    return bits, metric, best_offset


def nbfm_modulate(
    audio: np.ndarray,
    fs_audio: int = FS_AUDIO,
    fs_rf: int = FS_RF,
    max_dev: float = NBFM_DEV,
) -> np.ndarray:
    """Converte sinal de áudio em banda base complexa I/Q usando NBFM."""
    up = fs_rf // fs_audio
    audio_rf = resample_poly(audio.astype(np.float64), up, 1)
    phase = 2.0 * np.pi * max_dev * np.cumsum(audio_rf) / fs_rf
    return np.exp(1j * phase).astype(np.complex64)


def nbfm_demodulate(
    iq: np.ndarray,
    fs_rf: int = FS_RF,
    fs_audio: int = FS_AUDIO,
    max_dev: float = NBFM_DEV,
) -> np.ndarray:
    """Demodula sinal I/Q NBFM para áudio, removendo offset DC (CFO)."""
    # Estágio 1: 2.4 MHz -> 240 kHz
    fs_if = 240_000
    decim1 = fs_rf // fs_if
    # Mantém capturas longas em complex64 até a decimação, quando já ocupam 10× menos memória.
    iq_if = resample_poly(iq.astype(np.result_type(iq.dtype, np.complex64), copy=False), 1, decim1)

    # Filtro de canal em FI (±25 kHz) para rejeitar ruído fora da banda NBFM
    sos_if = butter(4, 25_000.0, btype="lowpass", fs=fs_if, output="sos")
    iq_if = sosfilt(sos_if, iq_if)

    # Discriminador FM por diferença de fase instantânea
    dphi = np.angle(iq_if[1:] * np.conj(iq_if[:-1]))
    inst_freq = dphi * (fs_if / (2.0 * np.pi))

    # Remove nível DC gerado por desvio de frequência entre osciladores (CFO)
    audio_if = (inst_freq - np.median(inst_freq)) / max_dev

    # Estágio 2: 240 kHz -> 48 kHz
    decim2 = fs_if // fs_audio
    audio = resample_poly(audio_if, 1, decim2)
    return np.clip(audio, -1.5, 1.5).astype(np.float32)


def save_wav(path: str, audio: np.ndarray, fs_audio: int = FS_AUDIO) -> None:
    """Salva sinal de áudio normalizado como arquivo WAV de 16 bits."""
    peak = float(np.max(np.abs(audio)))
    scaled = audio / peak if peak > 1.0 else audio
    pcm = np.int16(np.clip(scaled, -1.0, 1.0) * 32767)
    wavfile.write(path, fs_audio, pcm)
