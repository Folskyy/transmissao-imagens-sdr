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

    # Pede um par extra para evitar o caso em que uma versão antiga do rtl_sdr
    # zera o contador ao terminar exatamente em um limite de buffer USB.
    command = [
        "rtl_sdr", "-d", device, "-f", str(tuned_hz), "-s", str(FS_RF),
        "-g", str(gain_db), "-p", str(ppm), "-n", str(sample_count + 1), "-",
    ]
    iq = np.empty(sample_count, dtype=np.complex64)
    radians_per_sample = -2 * math.pi * RTL_LO_OFFSET_HZ / FS_RF
    rotation = np.exp(1j * radians_per_sample * np.arange(block_size)).astype(np.complex64)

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
                    cycles = (RTL_LO_OFFSET_HZ * start) % FS_RF
                    block *= rotation * np.exp(-2j * math.pi * cycles / FS_RF)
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
