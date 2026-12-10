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

    def test_windows_capture_preserves_phase_and_closes_radio(self):
        fake_module = MagicMock()
        radio = fake_module.RtlSdr.return_value
        size = 131_072
        n = np.arange(2 * size)
        carrier = 0.5 * np.exp(2j * np.pi * RTL_LO_OFFSET_HZ * n / FS_RF)
        raw = np.column_stack((carrier.real, carrier.imag))
        blocks = np.rint((raw + 1) * 127.5).astype(np.uint8).reshape(2, -1)

        def read(callback, *, num_bytes):
            self.assertEqual(num_bytes, 2 * size)
            for block in blocks:
                callback(block.tobytes(), None)

        radio.read_bytes_async.side_effect = read

        with patch.dict("sys.modules", {"rtlsdr": fake_module}), patch("rtl_capture.sys.platform", "win32"):
            result = capture_rtl_iq(920_000_000, (size + 0.5) / FS_RF, 1,
                                    device="00001", gain_db=30, ppm=2)
        fake_module.RtlSdr.assert_called_once_with(serial_number="00001")
        self.assertEqual(radio.center_freq, 919_900_000)
        self.assertEqual(radio.freq_correction, 2)
        self.assertEqual(len(result), size + 1)
        np.testing.assert_allclose(result, 0.5, atol=0.006)
        radio.cancel_read_async.assert_called_once()
        radio.close.assert_called_once()

    def test_windows_releases_dongle_after_usb_failure(self):
        fake_module = MagicMock()
        radio = fake_module.RtlSdr.return_value
        radio.read_bytes_async.side_effect = OSError("USB")
        with patch.dict("sys.modules", {"rtlsdr": fake_module}), patch("rtl_capture.sys.platform", "win32"):
            with self.assertRaises(OSError):
                capture_rtl_iq(920_000_000, 0.01, 1, device="0", gain_db=0, ppm=0)
        fake_module.RtlSdr.assert_called_once_with(device_index=0)
        self.assertEqual(radio.gain, "auto")
        radio.close.assert_called_once()

    def test_windows_rejects_short_usb_transfer_and_releases_dongle(self):
        fake_module = MagicMock()
        radio = fake_module.RtlSdr.return_value

        def read(callback, *, num_bytes):
            callback(bytes(num_bytes - 512), None)

        radio.read_bytes_async.side_effect = read
        with patch.dict("sys.modules", {"rtlsdr": fake_module}), patch("rtl_capture.sys.platform", "win32"):
            with self.assertRaisesRegex(RuntimeError, "Transferência USB parcial"):
                capture_rtl_iq(920_000_000, 0.01, 1, device="0", gain_db=0, ppm=0)
        radio.cancel_read_async.assert_called_once()
        radio.close.assert_called_once()

    def test_incomplete_capture_is_not_reported_as_packet_loss(self):
        with self.assertRaisesRegex(RuntimeError, "Captura RTL-SDR inválida"):
            self.capture(bytes(4), block_size=4, sample_count=8)

    def test_tuning_failure_is_rejected_even_if_rtl_sdr_returns_zero(self):
        with self.assertRaisesRegex(RuntimeError, "Captura RTL-SDR inválida"):
            self.capture(bytes(18), block_size=4, sample_count=8,
                         diagnostic=b"WARNING: Failed to set center freq.")


if __name__ == "__main__":
    unittest.main()
