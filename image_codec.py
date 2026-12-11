"""Codificação e reconstrução de imagens em tons de cinza para transmissão SDR."""

import numpy as np
from PIL import Image, ImageDraw


def generate_test_image(width: int = 64, height: int = 64) -> Image.Image:
    """Gera uma imagem de teste em tons de cinza com gradiente e formas nítidas."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    grad = np.tile(x, (height, 1))
    img = Image.fromarray(grad, mode="L")
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, width - 5, height - 5], outline=255, width=1)
    draw.ellipse([width // 4, height // 4, 3 * width // 4, 3 * height // 4], fill=40, outline=240, width=2)
    draw.text((width // 2 - 14, height // 2 - 6), "SDR", fill=255)
    return img


def encode_image(
    image_path: str | None = None,
    width: int = 64,
    height: int = 64,
    bits_per_pixel: int = 4,
) -> tuple[bytes, np.ndarray]:
    """Carrega (ou gera) imagem, converte para cinza, quantiza e empacota em bytes."""
    if bits_per_pixel not in (4, 8):
        raise ValueError("bits_per_pixel deve ser 4 ou 8.")

    if image_path is None:
        img = generate_test_image(width, height)
    else:
        img = Image.open(image_path).convert("L").resize((width, height), Image.Resampling.LANCZOS)

    arr = np.asarray(img, dtype=np.uint8)

    if bits_per_pixel == 4:
        q = arr >> 4  # 0..15 (16 níveis de cinza)
        ref = (q << 4).astype(np.uint8)
        flat = q.reshape(-1)
        if len(flat) % 2 != 0:
            flat = np.append(flat, 0)
        packed = ((flat[0::2] << 4) | flat[1::2]).astype(np.uint8).tobytes()
    else:
        ref = arr.copy()
        packed = arr.tobytes()

    return packed, ref


def decode_image(
    packets: dict[int, bytes],
    total_packets: int,
    width: int = 64,
    height: int = 64,
    bits_per_pixel: int = 4,
    rows_per_packet: int = 2,
) -> tuple[np.ndarray, int]:
    """Reconstrói a imagem a partir dos pacotes válidos recebidos."""
    bytes_per_row = width // 2 if bits_per_pixel == 4 else width
    expected_payload = bytes_per_row * rows_per_packet

    canvas = np.full((height, width), 128, dtype=np.uint8)  # Cinza neutro para linhas perdidas
    missing = 0

    for seq_id in range(total_packets):
        payload = packets.get(seq_id)
        if payload is None or len(payload) < expected_payload:
            missing += 1
            continue

        row_start = seq_id * rows_per_packet
        raw = np.frombuffer(payload[:expected_payload], dtype=np.uint8)

        if bits_per_pixel == 4:
            hi = (raw >> 4) << 4
            lo = (raw & 0x0F) << 4
            pixels = np.empty(raw.size * 2, dtype=np.uint8)
            pixels[0::2] = hi
            pixels[1::2] = lo
        else:
            pixels = raw

        block = pixels.reshape((rows_per_packet, width))
        row_end = min(row_start + rows_per_packet, height)
        canvas[row_start:row_end, :] = block[: row_end - row_start, :]

    return canvas, missing


def pack_gray_indices(indices: np.ndarray, bits_per_pixel: int, payload_size: int) -> bytes:
    """Empacota índices de tons em cargas de tamanho fixo, sem dividir pixels entre pacotes."""
    pixels_per_packet = payload_size * 8 // bits_per_pixel
    padded = np.pad(indices, (0, (-indices.size) % pixels_per_packet))
    shifts = np.arange(bits_per_pixel - 1, -1, -1, dtype=np.uint8)
    pixel_bits = (padded[:, None] >> shifts) & 1
    return np.packbits(pixel_bits.reshape(-1, pixels_per_packet * bits_per_pixel), axis=1).tobytes()


def restore_gray_pixels(
    packets: dict[int, bytes], pixel_count: int, tones: np.ndarray, payload_size: int,
) -> tuple[np.ndarray, int]:
    """Remonta os pixels na ordem original e marca dados ausentes com cinza neutro."""
    bits_per_pixel = (len(tones) - 1).bit_length()
    pixels_per_packet = payload_size * 8 // bits_per_pixel
    pixels = np.full(pixel_count, 128, dtype=np.uint8)
    valid_packets = 0

    shifts = np.arange(bits_per_pixel - 1, -1, -1, dtype=np.uint8)
    for seq, payload in packets.items():
        start = seq * pixels_per_packet
        if not 0 <= start < pixel_count or len(payload) != payload_size:
            continue
        count = min(pixels_per_packet, pixel_count - start)
        bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), count=count * bits_per_pixel)
        indices = np.sum(bits.reshape(count, bits_per_pixel) << shifts, axis=1)
        if np.any(indices >= len(tones)):
            continue
        pixels[start : start + count] = tones[indices]
        valid_packets += 1
    return pixels, valid_packets


def compute_metrics(ref: np.ndarray, rec: np.ndarray) -> dict[str, float]:
    """Calcula MSE e PSNR entre a imagem quantizada de referência e a recebida."""
    diff = ref.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff**2))
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10((255.0**2) / mse))
    mae = float(np.mean(np.abs(diff)))
    return {"mse": mse, "psnr_db": psnr, "mae": mae}
