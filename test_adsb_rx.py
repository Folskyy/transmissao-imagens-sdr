"""Diagnóstico e recepção ADS-B (1090 MHz) no ADALM-PLUTO com oversampling (4 MSPS) e auto-teste."""

import time
import numpy as np
import adi
import iio


SAMPLE_RATE = 4_000_000  # 4 MSPS -> 2 amostras por chip de 0.5 us (2 fases possíveis)
FREQ_ADSB = 1_090_000_000
MODES_GENERATOR = 0x1FFF409
CHARSET = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ##### ###############0123456789######"


def find_pluto_uri() -> str:
    for uri, desc in iio.scan_contexts().items():
        if "PlutoSDR" in desc or "ADALM-PLUTO" in desc:
            return uri
    raise RuntimeError("Nenhum ADALM-PLUTO encontrado via libiio.")


def crc24_modes(frame_bytes: bytes) -> int:
    """Calcula síndrome CRC-24 Mode-S sobre 14 bytes (112 bits); 0 = válido."""
    crc = 0
    for b in frame_bytes:
        crc ^= b << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= MODES_GENERATOR
    return crc & 0xFFFFFF


def build_1bit_syndrome_table() -> dict[int, int]:
    """Tabela de síndromes para corrigir até 1 erro de bit em quadros de 112 bits."""
    table: dict[int, int] = {}
    for bit_pos in range(112):
        buf = bytearray(14)
        buf[bit_pos // 8] = 1 << (7 - (bit_pos % 8))
        syn = crc24_modes(bytes(buf))
        table[syn] = bit_pos
    return table


SYNDROME_1BIT = build_1bit_syndrome_table()


def decode_callsign(msg: bytes) -> str:
    c = (
        (msg[5] << 40)
        | (msg[6] << 32)
        | (msg[7] << 24)
        | (msg[8] << 16)
        | (msg[9] << 8)
        | msg[10]
    )
    chars = []
    for shift in range(42, -1, -6):
        idx = (c >> shift) & 0x3F
        chars.append(CHARSET[idx] if idx < len(CHARSET) else " ")
    return "".join(chars).strip()


def self_test_official_vector():
    """Valida o decodificador contra um quadro oficial Mode-S DF=17 (ICAO 4840D6, KLM1023)."""
    official_hex = "8D4840D6202CC371C32CE0576098"
    frame = bytes.fromhex(official_hex)
    assert crc24_modes(frame) == 0, "Falha no CRC-24 oficial"
    assert frame[1:4].hex().upper() == "4840D6"
    assert decode_callsign(frame) == "KLM1023"

    # Testa também correção de 1 bit errado
    corrupted = bytearray(frame)
    corrupted[6] ^= 0x04
    syn = crc24_modes(bytes(corrupted))
    assert syn in SYNDROME_1BIT
    bit_pos = SYNDROME_1BIT[syn]
    corrupted[bit_pos // 8] ^= 1 << (7 - (bit_pos % 8))
    assert bytes(corrupted) == frame
    print("[Auto-teste oficial] Vetor Mode-S DF17 (KLM1023 / 4840D6) + correção 1-bit: OK")


def analyze_phase(mag_2msps: np.ndarray) -> tuple[int, list[dict], list[tuple[float, str]]]:
    """Analisa uma fase a 2 MSPS retornando candidatos, quadros válidos e top suspeitos."""
    noise = float(np.median(mag_2msps))
    thresh = max(noise * 3.0, 1e-6)
    n = len(mag_2msps) - 240
    if n <= 0:
        return 0, [], []

    cand_mask = (
        (mag_2msps[:n] > thresh)
        & (mag_2msps[2 : n + 2] > thresh)
        & (mag_2msps[7 : n + 7] > thresh)
        & (mag_2msps[9 : n + 9] > thresh)
        & (mag_2msps[:n] > mag_2msps[1 : n + 1])
        & (mag_2msps[2 : n + 2] > mag_2msps[3 : n + 3])
        & (mag_2msps[7 : n + 7] > mag_2msps[6 : n + 6])
        & (mag_2msps[9 : n + 9] > mag_2msps[8 : n + 8])
    )
    indices = np.flatnonzero(cand_mask)

    decoded = []
    top_suspects: list[tuple[float, str]] = []
    i_idx = 0

    while i_idx < len(indices):
        idx = int(indices[i_idx])
        high_avg = 0.25 * (mag_2msps[idx] + mag_2msps[idx + 2] + mag_2msps[idx + 7] + mag_2msps[idx + 9])
        low_avg = (
            mag_2msps[idx + 1]
            + mag_2msps[idx + 3]
            + mag_2msps[idx + 4]
            + mag_2msps[idx + 5]
            + mag_2msps[idx + 6]
            + mag_2msps[idx + 8]
        ) / 6.0
        ratio = high_avg / max(low_avg, 1e-6)

        if ratio > 1.8:
            data_slice = mag_2msps[idx + 16 : idx + 16 + 224]
            bits = (data_slice[0::2] > data_slice[1::2]).astype(np.uint8)
            frame = bytearray(np.packbits(bits).tobytes())
            df = (frame[0] >> 3) & 0x1F

            if df in (17, 18):
                syn = crc24_modes(bytes(frame))
                fixed_bits = 0
                if syn != 0 and syn in SYNDROME_1BIT:
                    bit_pos = SYNDROME_1BIT[syn]
                    frame[bit_pos // 8] ^= 1 << (7 - (bit_pos % 8))
                    syn = crc24_modes(bytes(frame))
                    fixed_bits = 1

                if syn == 0:
                    icao = bytes(frame[1:4]).hex().upper()
                    tc = (frame[4] >> 3) & 0x1F
                    info = {
                        "df": df,
                        "icao": icao,
                        "tc": tc,
                        "fixed_bits": fixed_bits,
                        "snr_ratio": ratio,
                        "raw": bytes(frame).hex().upper(),
                    }
                    if 1 <= tc <= 4:
                        info["callsign"] = decode_callsign(bytes(frame))
                    decoded.append(info)
                    while i_idx < len(indices) and indices[i_idx] < idx + 240:
                        i_idx += 1
                    continue

            top_suspects.append((ratio, f"DF={df:2d} ICAO?={bytes(frame[1:4]).hex().upper()} raw={bytes(frame[:6]).hex().upper()}"))
        i_idx += 1

    top_suspects.sort(reverse=True, key=lambda x: x[0])
    return len(indices), decoded, top_suspects[:5]


def main():
    self_test_official_vector()

    uri = find_pluto_uri()
    print(f"Conectando em {uri} | Sintonizando {FREQ_ADSB/1e6:.0f} MHz (4 MSPS, 2 fases)...")
    sdr = adi.Pluto(uri)
    sdr.sample_rate = SAMPLE_RATE
    sdr.rx_lo = FREQ_ADSB
    sdr.rx_rf_bandwidth = 3_000_000
    sdr.rx_gain_control_mode_chan0 = "manual"
    sdr.rx_hardwaregain_chan0 = 70
    sdr.rx_buffer_size = 1_000_000  # 250 ms por buffer a 4 MSPS

    for _ in range(2):
        sdr.rx()

    duration_s = 10.0
    n_buffers = int(duration_s / 0.25)
    total_cands = 0
    all_msgs = []
    all_suspects: list[tuple[float, str]] = []
    max_peak = 0.0
    median_noise = []

    print(f"Escutando 1090 MHz por {duration_s:.0f} segundos...")
    t0 = time.time()
    for _ in range(n_buffers):
        iq = sdr.rx()
        mag = np.abs(iq)
        max_peak = max(max_peak, float(np.max(mag)))
        median_noise.append(float(np.median(mag)))

        # Testa fase par (0::2) e fase ímpar (1::2)
        for phase_mag in (mag[0::2], mag[1::2]):
            cands, msgs, suspects = analyze_phase(phase_mag)
            total_cands += cands
            all_msgs.extend(msgs)
            all_suspects.extend(suspects)

    elapsed = time.time() - t0
    avg_noise = float(np.mean(median_noise))
    print(f"\nCaptura concluída em {elapsed:.2f} s | Piso mediano: {avg_noise:.1f} | Pico ADC: {max_peak:.1f}")
    print(f"Candidatos a preâmbulo: {total_cands} | Quadros ADS-B válidos (CRC-24 OK): {len(all_msgs)}")

    if all_msgs:
        seen = {}
        for m in all_msgs:
            seen.setdefault(m["icao"], set())
            if "callsign" in m:
                seen[m["icao"]].add(m["callsign"])
        print("\nAeronaves decodificadas com CRC-24 válido:")
        for icao, calls in seen.items():
            print(f"  - ICAO {icao} | Callsign: {', '.join(sorted(calls)) if calls else '(não capturado)'}")
    else:
        all_suspects.sort(reverse=True, key=lambda x: x[0])
        print("\nTop 5 candidatos mais fortes (para diagnóstico):")
        for ratio, desc in all_suspects[:5]:
            print(f"  - ratio={ratio:.2f}x | {desc}")


if __name__ == "__main__":
    main()
