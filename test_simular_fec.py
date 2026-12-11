"""Reproduz o limite de correção do Reed–Solomon no fluxo de imagem."""

import unittest

import numpy as np

from image_codec import generate_test_image
from preparar_imagem import quantizar
from simular_fec import ERROR_COUNTS, simulate_case


class TestMargemFec(unittest.TestCase):
    def test_reconstroi_todos_os_pixels_ate_o_limite(self):
        reference = np.asarray(quantizar(generate_test_image(), 16))

        for errors in ERROR_COUNTS[:-1]:
            with self.subTest(errors=errors):
                restored, result = simulate_case(reference, 16, errors, seed=42)
                np.testing.assert_array_equal(restored, reference)
                self.assertEqual(result["pacotes_validos"], result["pacotes_totais"])
                self.assertEqual(result["bits_invertidos"], result["pacotes_afetados"] * errors)
                self.assertEqual(result["mse"], 0.0)

    def test_cenario_acima_do_limite_mostra_perda(self):
        reference = np.asarray(quantizar(generate_test_image(), 16))
        restored, result = simulate_case(reference, 16, ERROR_COUNTS[-1], seed=42)

        self.assertEqual(restored.shape, reference.shape)
        self.assertEqual(result["pacotes_afetados"], 16)
        self.assertGreaterEqual(result["pacotes_validos"], 16)
        self.assertLess(result["pacotes_validos"], result["pacotes_totais"])
        self.assertGreater(result["mse"], 0.0)


if __name__ == "__main__":
    unittest.main()
