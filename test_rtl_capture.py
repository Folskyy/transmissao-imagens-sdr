"""Regressões da captura do RTL-SDR sem depender de um dongle USB."""

import io
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from rtl_capture import FS_RF, RTL_LO_OFFSET_HZ, capture_rtl_iq


class TestRtlCapture(unittest.TestCase):
    def capture(self, raw, block_size, sample_count, diagnostic=b""):
        process = MagicMock()
        process.stdout = io.BytesIO(raw)
        process.wait.return_value = 0
        process.poll.return_value = 0

        def open_capture(*args, stderr, **kwargs):
            stderr.write(diagnostic)
            return process

        with patch("rtl_capture.subprocess.Popen", side_effect=open_capture) as popen:
            iq = capture_rtl_iq(
                915_000_000, (sample_count - 0.5) / FS_RF, block_size,
                device="0", gain_db=30, ppm=5,
            )
        return iq, popen.call_args.args[0]

    def test_u8_iq_is_recentered_with_continuous_phase_between_blocks(self):
        block_size = 17
        sample_count = 2 * block_size
        n = np.arange(sample_count + 1)
        input_iq = (30 + 15j) * np.exp(2j * np.pi * RTL_LO_OFFSET_HZ * n / FS_RF)
        raw = np.column_stack((input_iq.real, input_iq.imag))
        raw_bytes = np.rint(raw + 127.5).astype(np.uint8).tobytes()

        iq, command = self.capture(raw_bytes, block_size, sample_count)

        self.assertEqual(iq.dtype, np.complex64)
        self.assertEqual(len(iq), sample_count)
        np.testing.assert_allclose(iq, 30 + 15j, atol=0.8)
        self.assertEqual(command[command.index("-f") + 1], "914900000")
        self.assertEqual(command[command.index("-n") + 1], str(sample_count + 1))
        self.assertEqual(command[command.index("-p") + 1], "5")

    def test_incomplete_capture_is_not_reported_as_packet_loss(self):
        with self.assertRaisesRegex(RuntimeError, "Captura RTL-SDR inválida"):
            self.capture(bytes(4), block_size=4, sample_count=8)

    def test_tuning_failure_is_rejected_even_if_rtl_sdr_returns_zero(self):
        with self.assertRaisesRegex(RuntimeError, "Captura RTL-SDR inválida"):
            self.capture(bytes(18), block_size=4, sample_count=8,
                         diagnostic=b"WARNING: Failed to set center freq.")


if __name__ == "__main__":
    unittest.main()
