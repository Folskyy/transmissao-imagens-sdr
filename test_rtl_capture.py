"""Regressões da captura do RTL-SDR sem depender de um dongle USB."""

import io
from pathlib import Path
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

        with patch("rtl_capture.sys.platform", "linux"), patch("rtl_capture.subprocess.Popen", side_effect=open_capture) as popen:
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

    def capture_windows(self, raw, block_size, sample_count, exit_code=0):
        process = MagicMock()
        process.__enter__.return_value = process
        process.poll.side_effect = (None, exit_code)
        process.wait.return_value = exit_code

        def open_capture(command, *, cwd, **kwargs):
            (Path(cwd) / command[-1]).write_bytes(raw)
            return process

        with (
            patch("rtl_capture.sys.platform", "win32"),
            patch("rtl_capture.shutil.which", return_value="rtl_sdr.exe"),
            patch("rtl_capture.subprocess.Popen", side_effect=open_capture) as popen,
        ):
            iq = capture_rtl_iq(
                920_000_000, (sample_count - 0.5) / FS_RF, block_size,
                device="00001", gain_db=15, ppm=19, executable="rtl_sdr.exe",
            )
        return iq, popen.call_args.args[0]

    def test_windows_recovers_iq_from_native_process(self):
        block_size = 17
        sample_count = 2 * block_size
        n = np.arange(sample_count + 1)
        carrier = (28 + 15j) * np.exp(2j * np.pi * RTL_LO_OFFSET_HZ * n / FS_RF)
        raw = np.column_stack((carrier.real, carrier.imag))
        samples = np.rint(raw + 127.5).astype(np.uint8).tobytes()

        iq, command = self.capture_windows(samples, block_size, sample_count)

        np.testing.assert_allclose(iq, 28 + 15j, atol=0.8)
        self.assertEqual(command[command.index("-d") + 1], "00001")
        self.assertEqual(command[command.index("-f") + 1], "919900000")
        self.assertEqual(command[command.index("-p") + 1], "19")
        self.assertEqual(command[command.index("-n") + 1], str(sample_count + 1))
        self.assertEqual(command[-1], "capture.iq")

    def test_windows_rejects_access_violation_in_native_process(self):
        with self.assertRaisesRegex(RuntimeError, "0xC0000005 e 18/18 bytes"):
            self.capture_windows(bytes(18), block_size=4, sample_count=8, exit_code=0xC0000005)

    def test_windows_rejects_partial_file_even_if_native_process_exits_successfully(self):
        with self.assertRaisesRegex(RuntimeError, "0x00000000 e 4/18 bytes"):
            self.capture_windows(bytes(4), block_size=4, sample_count=8)

    def test_incomplete_capture_is_not_reported_as_packet_loss(self):
        with self.assertRaisesRegex(RuntimeError, "Captura RTL-SDR inválida"):
            self.capture(bytes(4), block_size=4, sample_count=8)

    def test_tuning_failure_is_rejected_even_if_rtl_sdr_returns_zero(self):
        with self.assertRaisesRegex(RuntimeError, "Captura RTL-SDR inválida"):
            self.capture(bytes(18), block_size=4, sample_count=8,
                         diagnostic=b"WARNING: Failed to set center freq.")


if __name__ == "__main__":
    unittest.main()
