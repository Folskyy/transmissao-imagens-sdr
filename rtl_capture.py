"""Captura de I/Q do RTL-SDR para o demodulador NBFM do projeto."""

import math
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Timer

import numpy as np

from modem import FS_RF


RTL_LO_OFFSET_HZ = 100_000
# O contador de bytes de rtl_sdr é uint32 e há dois bytes por amostra I/Q.
MAX_RTL_SAMPLES = (2**32 - 1) // 2


def _channel_rotation(block_size):
    phase_step = -2j * np.pi * RTL_LO_OFFSET_HZ / FS_RF
    return np.exp(phase_step * np.arange(block_size)).astype(np.complex64)


def _recenter(block, rotation, start):
    cycles = (RTL_LO_OFFSET_HZ * start) % FS_RF
    block *= rotation[:len(block)] * np.exp(-2j * np.pi * cycles / FS_RF)


def _capture_windows(tuned_hz, sample_count, device, gain_db, ppm):
    """Lê o dongle via librtlsdr/WinUSB e desloca a portadora para banda base."""
    try:
        from rtlsdr import RtlSdr
    except (ImportError, OSError) as error:
        raise RuntimeError("Instale requirements-rx-windows.txt com o Python do receptor.") from error

    # O driver mantém várias transferências USB em voo. O callback só copia as amostras.
    usb_bytes = 262_144
    iq = np.empty(sample_count, dtype=np.complex64)
    if device.isdecimal() and str(int(device)) == device:
        radio = RtlSdr(device_index=int(device))
    else:
        radio = RtlSdr(serial_number=device)

    received = 0
    receive_error = None

    def collect(raw, _context):
        nonlocal received, receive_error
        try:
            if len(raw) != usb_bytes:
                raise RuntimeError(f"Transferência USB parcial no RTL-SDR ({len(raw)}/{usb_bytes} bytes).")
            count = min(usb_bytes // 2, sample_count - received)
            if received == 0:
                print(f"RX pronto. Envie uma imagem agora. Janela de {sample_count / FS_RF:.1f} s.", flush=True)
            samples = np.frombuffer(raw, dtype=np.uint8, count=2 * count)
            block = iq[received : received + count]
            block.real = samples[0::2]
            block.imag = samples[1::2]
            received += count
        except BaseException as error:
            # O ctypes não propaga exceções do callback ao chamador da leitura.
            receive_error = error
        if receive_error is not None or received == sample_count:
            radio.cancel_read_async()

    try:
        radio.sample_rate = FS_RF
        if ppm:
            radio.freq_correction = ppm
        radio.center_freq = tuned_hz
        radio.gain = "auto" if gain_db == 0 else gain_db
        print(f"RTL-SDR em {tuned_hz / 1e6:.3f} MHz, taxa {FS_RF} S/s.", flush=True)
        radio.read_bytes_async(collect, num_bytes=usb_bytes)
        if receive_error is not None:
            raise receive_error
        if received != sample_count:
            raise RuntimeError(f"Captura USB incompleta ({received}/{sample_count} amostras I/Q).")
        print(f"Captura concluída. {received} amostras I/Q recebidas. Fechando o RTL-SDR.", flush=True)
    finally:
        radio.close()

    block_size = usb_bytes // 2
    rotation = _channel_rotation(block_size)
    for start in range(0, sample_count, block_size):
        block = iq[start : start + block_size]
        block /= 127.5
        block -= 1 + 1j
        _recenter(block, rotation, start)
    return iq


def capture_rtl_iq(frequency_hz, seconds, block_size, *, device, gain_db, ppm):
    """Captura uma janela a 2,4 MSPS e recentraliza digitalmente a portadora."""
    tuned_hz = frequency_hz - RTL_LO_OFFSET_HZ
    if not 0 < tuned_hz <= 2**32 - 1:
        raise ValueError("Frequência fora da faixa numérica do rtl_sdr.")
    if seconds > MAX_RTL_SAMPLES / FS_RF:
        raise ValueError("Janela de captura acima do limite do rtl_sdr.")

    block_count = math.ceil(seconds * FS_RF / block_size)
    sample_count = block_count * block_size
    if sample_count + 1 > MAX_RTL_SAMPLES:
        raise ValueError("Janela de captura acima do limite do rtl_sdr.")

    if sys.platform == "win32":
        return _capture_windows(tuned_hz, sample_count, device, gain_db, ppm)

    # Pede um par extra para evitar o caso em que uma versão antiga do rtl_sdr
    # zera o contador ao terminar exatamente em um limite de buffer USB.
    command = [
        "rtl_sdr", "-d", device, "-f", str(tuned_hz), "-s", str(FS_RF),
        "-g", str(gain_db), "-p", str(ppm), "-n", str(sample_count + 1), "-",
    ]
    iq = np.empty(sample_count, dtype=np.complex64)
    rotation = _channel_rotation(block_size)

    with TemporaryFile() as log:
        try:
            capture = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
        except FileNotFoundError as error:
            raise RuntimeError("Comando rtl_sdr ausente. No Ubuntu, instale o pacote rtl-sdr.") from error

        with capture:
            timeout = Timer(sample_count / FS_RF + 15, capture.kill)
            timeout.start()
            complete = False
            try:
                for start in range(0, sample_count, block_size):
                    raw = capture.stdout.read(2 * block_size)
                    if len(raw) != 2 * block_size:
                        break
                    if start == 0:
                        print(f"RX pronto. Envie uma imagem agora. Janela de {sample_count / FS_RF:.1f} s.", flush=True)
                    samples = np.frombuffer(raw, dtype=np.uint8)
                    block = iq[start : start + block_size]
                    block.real = samples[0::2]
                    block.imag = samples[1::2]
                    block -= 127.5 + 127.5j
                    _recenter(block, rotation, start)
                else:
                    complete = len(capture.stdout.read(2)) == 2
                returncode = capture.wait()
            finally:
                timeout.cancel()
                if capture.poll() is None:
                    capture.kill()
        log.seek(0)
        diagnostic = log.read().decode(errors="replace").strip()

    if diagnostic:
        print(diagnostic, file=sys.stderr)
    if returncode != 0 or not complete or "WARNING: Failed to" in diagnostic:
        raise RuntimeError("Captura RTL-SDR inválida. Confira o diagnóstico do rtl_sdr acima.")
    return iq
