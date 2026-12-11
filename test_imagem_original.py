"""Validação do empacotamento de imagens na resolução original."""

import unittest

import numpy as np
from PIL import Image

from image_codec import pack_gray_indices, restore_gray_pixels
from preparar_imagem import niveis_de_cinza, quantizar


class TestImagemOriginal(unittest.TestCase):
    def test_tons_e_dimensoes_impares_sobrevivem_ao_empacotamento(self):
        original = Image.fromarray(np.arange(17 * 31, dtype=np.uint8).reshape(17, 31))
        for levels in (2, 5, 16, 33, 65, 256):
            with self.subTest(levels=levels):
                quantized = quantizar(original, levels)
                self.assertEqual(quantized.size, original.size)

                pixels = np.asarray(quantized)
                tones = np.asarray(niveis_de_cinza(levels), dtype=np.uint8)
                indices = np.searchsorted(tones, pixels.ravel()).astype(np.uint8)
                packed = pack_gray_indices(indices, (levels - 1).bit_length(), 64)
                packets = {seq: packed[start : start + 64] for seq, start in enumerate(range(0, len(packed), 64))}
                restored, valid = restore_gray_pixels(packets, pixels.size, tones, 64)

                self.assertEqual(valid, len(packets))
                np.testing.assert_array_equal(restored.reshape(pixels.shape), pixels)

    def test_pacotes_ausentes_nao_deslocam_pixels_seguintes(self):
        tones = np.asarray([0, 255], dtype=np.uint8)
        packed = pack_gray_indices(np.ones(1031, dtype=np.uint8), 1, 64)
        restored, valid = restore_gray_pixels({0: packed[:64], 2: packed[128:192]}, 1031, tones, 64)

        self.assertEqual(valid, 2)
        np.testing.assert_array_equal(restored[:512], 255)
        np.testing.assert_array_equal(restored[512:1024], 128)
        np.testing.assert_array_equal(restored[1024:], 255)


if __name__ == "__main__":
    unittest.main()
