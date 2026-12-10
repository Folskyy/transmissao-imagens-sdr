"""Enquadramento em pacotes, CRC-32, FEC Reed-Solomon e sincronização de quadro."""

import struct
import zlib
import numpy as np
from reedsolo import RSCodec, ReedSolomonError


PREAMBLE_BYTES = b"\x55\x55\x55\x55"   # 32 bits alternados para estabilização
SYNC_WORD_BYTES = b"\xD3\x91"          # 16 bits de palavra de sincronismo
HEADER_FMT = "!HH"                     # seq_id (uint16), total_packets (uint16)
HEADER_SIZE = struct.calcsize(HEADER_FMT)
CRC_SIZE = 4


def _bytes_to_bits(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr)


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    rem = len(bits) % 8
    if rem:
        bits = bits[: len(bits) - rem]
    return np.packbits(bits).tobytes()


def build_packets(
    data: bytes,
    payload_size: int = 64,
    rs_nsym: int = 16,
    gap_bits: int = 16,
) -> tuple[np.ndarray, int, int]:
    """Segmenta os dados, adiciona cabeçalho+CRC+FEC e gera o bitstream com preâmbulo."""
    if len(data) % payload_size != 0:
        pad = payload_size - (len(data) % payload_size)
        data = data + b"\x00" * pad

    total_packets = len(data) // payload_size
    rsc = RSCodec(rs_nsym) if rs_nsym > 0 else None
    frame_bytes_len = HEADER_SIZE + payload_size + CRC_SIZE + rs_nsym

    bit_chunks = []
    gap = np.zeros(gap_bits, dtype=np.uint8)

    for seq_id in range(total_packets):
        payload = data[seq_id * payload_size : (seq_id + 1) * payload_size]
        header = struct.pack(HEADER_FMT, seq_id, total_packets)
        body = header + payload
        crc = struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)
        frame = body + crc
        if rsc is not None:
            frame = bytes(rsc.encode(frame))

        full_packet = PREAMBLE_BYTES + SYNC_WORD_BYTES + frame
        bit_chunks.append(_bytes_to_bits(full_packet))
        bit_chunks.append(gap)

    return np.concatenate(bit_chunks), total_packets, frame_bytes_len


def parse_bitstream(
    rx_bits: np.ndarray,
    payload_size: int = 64,
    rs_nsym: int = 16,
    max_sync_bit_errors: int = 1,
    *,
    expected_total: int | None = None,
) -> tuple[dict[int, bytes], dict[str, int]]:
    """Localiza SYNC_WORD no fluxo de bits, decodifica Reed-Solomon e valida CRC-32."""
    sync_bits = _bytes_to_bits(SYNC_WORD_BYTES)
    sync_len = len(sync_bits)
    frame_bytes_len = HEADER_SIZE + payload_size + CRC_SIZE + rs_nsym
    frame_bits_len = frame_bytes_len * 8

    rsc = RSCodec(rs_nsym) if rs_nsym > 0 else None
    recovered: dict[int, bytes] = {}
    stats = {
        "sync_hits": 0,
        "crc_ok": 0,
        "crc_fail": 0,
        "rs_fail": 0,
        "rs_corrected_bytes": 0,
    }

    rx = np.asarray(rx_bits, dtype=np.uint8)
    n_bits = len(rx)
    if n_bits < sync_len + frame_bits_len:
        return recovered, stats

    # Correlação rápida de Hamming para encontrar todas as posições candidatas ao SYNC_WORD
    # Converte {0,1} para {-1,+1}: match perfeito dá soma == sync_len
    rx_bip = 2 * rx[: n_bits - frame_bits_len].astype(np.int16) - 1
    sync_bip = 2 * sync_bits.astype(np.int16) - 1
    corr = np.correlate(rx_bip, sync_bip, mode="valid")
    min_score = sync_len - 2 * max_sync_bit_errors

    idx = 0
    limit = len(corr)
    while idx < limit:
        if corr[idx] >= min_score:
            stats["sync_hits"] += 1
            start = idx + sync_len
            raw_frame = _bits_to_bytes(rx[start : start + frame_bits_len])

            if rsc is not None:
                try:
                    dec_msg, _, errata_pos = rsc.decode(raw_frame)
                    stats["rs_corrected_bytes"] += len(errata_pos)
                    frame_plain = bytes(dec_msg)
                except ReedSolomonError:
                    stats["rs_fail"] += 1
                    idx += 1
                    continue
            else:
                frame_plain = raw_frame

            body = frame_plain[: HEADER_SIZE + payload_size]
            crc_rx = struct.unpack("!I", frame_plain[HEADER_SIZE + payload_size :])[0]
            crc_calc = zlib.crc32(body) & 0xFFFFFFFF

            if crc_rx == crc_calc:
                seq_id, total = struct.unpack(HEADER_FMT, body[:HEADER_SIZE])
                if expected_total is not None and (total != expected_total or seq_id >= total):
                    idx += 1
                    continue
                recovered[seq_id] = body[HEADER_SIZE:]
                stats["crc_ok"] += 1
                idx += sync_len + frame_bits_len  # Avança após o pacote válido
                continue
            else:
                stats["crc_fail"] += 1
        idx += 1

    return recovered, stats
