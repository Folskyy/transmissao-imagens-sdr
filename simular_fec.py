"""Simula erros nos bits de pacotes da imagem perto do limite do Reed–Solomon."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from framing import PREAMBLE_BYTES, SYNC_WORD_BYTES, build_packets, parse_bitstream
from image_codec import compute_metrics, generate_test_image, pack_gray_indices, restore_gray_pixels
from preparar_imagem import niveis_de_cinza, quantizar
from run_pluto_image import GAP_BITS, PACKETS_PER_BURST, PAYLOAD_SIZE


PARITY_BYTES = 16
CORRECTION_LIMIT = PARITY_BYTES // 2
ERROR_COUNTS = (0, CORRECTION_LIMIT - 1, CORRECTION_LIMIT, CORRECTION_LIMIT + 1)


def corrupt_bits(bitstream, frame_bytes, first_packet, errors_per_packet, rng):
    """Inverte um bit em cada byte sorteado no trecho protegido pelo Reed–Solomon."""
    corrupted = bitstream.copy()
    if errors_per_packet == 0:
        return corrupted, 0

    prefix_bits = 8 * (len(PREAMBLE_BYTES) + len(SYNC_WORD_BYTES))
    packet_bits = prefix_bits + 8 * frame_bytes + GAP_BITS
    affected = 0
    for slot, start in enumerate(range(0, len(bitstream), packet_bits)):
        if (first_packet + slot) % 2:
            continue
        # Reutiliza as mesmas posições de byte e de bit até a quantidade de cada cenário.
        byte_offsets = rng.choice(frame_bytes, size=ERROR_COUNTS[-1], replace=False)[:errors_per_packet]
        bit_offsets = rng.integers(0, 8, size=ERROR_COUNTS[-1])[:errors_per_packet]
        corrupted[start + prefix_bits + 8 * byte_offsets + bit_offsets] ^= 1
        affected += 1
    return corrupted, affected


def simulate_case(reference, levels, errors_per_packet, seed):
    tones = np.asarray(niveis_de_cinza(levels), dtype=np.uint8)
    bits_per_pixel = (levels - 1).bit_length()
    pixels_per_burst = PACKETS_PER_BURST * (PAYLOAD_SIZE * 8 // bits_per_pixel)
    pixels = reference.ravel()
    received = np.empty_like(pixels)
    rng = np.random.default_rng(seed)
    total = affected = valid = protected_bits = 0

    for start in range(0, pixels.size, pixels_per_burst):
        source = pixels[start : start + pixels_per_burst]
        indices = np.searchsorted(tones, source).astype(np.uint8)
        payload = pack_gray_indices(indices, bits_per_pixel, PAYLOAD_SIZE)
        encoded, count, frame_bytes = build_packets(payload, PAYLOAD_SIZE, PARITY_BYTES, GAP_BITS)
        corrupted, injected = corrupt_bits(encoded, frame_bytes, total, errors_per_packet, rng)
        packets, _ = parse_bitstream(corrupted, PAYLOAD_SIZE, PARITY_BYTES)
        reconstructed, recovered = restore_gray_pixels(packets, source.size, tones, PAYLOAD_SIZE)
        received[start : start + source.size] = reconstructed

        total += count
        affected += injected
        valid += recovered
        protected_bits += count * frame_bytes * 8

    received = received.reshape(reference.shape)
    flipped_bits = affected * errors_per_packet
    metrics = compute_metrics(reference, received)
    return received, {
        "erros_por_pacote_afetado": errors_per_packet,
        "pacotes_afetados": affected,
        "bits_invertidos": flipped_bits,
        "ber_antes_fec_pct": 100 * flipped_bits / protected_bits,
        "pacotes_validos": valid,
        "pacotes_totais": total,
        "perda_pacotes_pct": 100 * (total - valid) / total,
        "mse": metrics["mse"],
        "mae": metrics["mae"],
        "psnr_db": metrics["psnr_db"],
        "semente": seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Imagem de entrada (padrão: imagem sintética de 64 × 64)")
    parser.add_argument("--niveis", type=int, default=16, help="Número de tons entre 2 e 256 (padrão: 16)")
    parser.add_argument("--seed", type=int, default=42, help="Semente do sorteio de erros (padrão: 42)")
    parser.add_argument("--saida", type=Path, default=Path("resultados-fec"), help="Pasta dos PNGs e do CSV")
    args = parser.parse_args()
    if not 2 <= args.niveis <= 256:
        parser.error("--niveis deve estar entre 2 e 256.")
    if args.seed < 0:
        parser.error("--seed deve ser não negativa.")

    reference_path = args.saida / "referencia.png"
    results_path = args.saida / "metricas.csv"
    image_paths = [args.saida / f"recebida-{errors:02d}-erros.png" for errors in ERROR_COUNTS]
    outputs = [reference_path, results_path, *image_paths]
    rows = []
    try:
        if args.image is None:
            original = generate_test_image()
        else:
            if any(path.exists() and path.samefile(args.image) for path in outputs):
                parser.error("Escolha uma pasta de saída que não sobrescreva a imagem de entrada.")
            with Image.open(args.image) as image:
                original = image.convert("L")

        reference = quantizar(original, args.niveis)
        pixels = np.asarray(reference, dtype=np.uint8)
        args.saida.mkdir(parents=True, exist_ok=True)
        reference.save(reference_path)
        print(f"Imagem de {reference.width} × {reference.height} pixels. "
              f"Reed–Solomon com {PARITY_BYTES} bytes de paridade, limite de {CORRECTION_LIMIT} erros por pacote.")

        for errors, path in zip(ERROR_COUNTS, image_paths):
            received, row = simulate_case(pixels, args.niveis, errors, args.seed)
            Image.fromarray(received).save(path)
            rows.append(row)
            print(f"{errors} erros/pacote afetado | {row['pacotes_validos']}/{row['pacotes_totais']} válidos"
                  f" | perda {row['perda_pacotes_pct']:.2f}% | MSE {row['mse']:.4f}"
                  f" | MAE {row['mae']:.4f} | PSNR {row['psnr_db']:.2f} dB")

        with results_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except OSError as error:
        parser.exit(1, f"Falha na simulação: {error}\n")
    print(f"Resultados salvos em {args.saida}.")


if __name__ == "__main__":
    main()
