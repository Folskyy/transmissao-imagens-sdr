"""Captura de I/Q do RTL-SDR para o demodulador NBFM do projeto."""

import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory, TemporaryFile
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


def _unpack_iq(raw, block, rotation, start):
    samples = np.frombuffer(raw, dtype=np.uint8)
    block.real = samples[0::2]
    block.imag = samples[1::2]
    block -= 127.5 + 127.5j
    _recenter(block, rotation, start)


def _capture_windows(command, sample_count, block_size):
    """Captura em arquivo para isolar o processo nativo do demodulador Python."""
    exe_path = shutil.which(command[0])
    if exe_path is None:
        raise RuntimeError("rtl_sdr.exe não encontrado. Informe o caminho completo com --rtl-exe.")
    command = [str(Path(exe_path).resolve()), *command[1:], "capture.iq"]
    seconds = sample_count / FS_RF
    expected_bytes = 2 * (sample_count + 1)

    with TemporaryDirectory() as directory, TemporaryFile() as log:
        raw_path = Path(directory) / "capture.iq"
        deadline = time.monotonic() + seconds + 15
        print(f"Capturando com {command[0]}.", flush=True)
        with subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                while process.poll() is None:
                    if raw_path.exists() and raw_path.stat().st_size > 0:
                        print(f"RX pronto. Envie uma imagem agora. Janela de {seconds:.1f} s.", flush=True)
                        break
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, seconds + 15)
                    time.sleep(0.05)
                exit_code = process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("O rtl_sdr.exe excedeu o tempo de captura.") from error
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                log.seek(0)
                diagnostic = log.read().decode(errors="replace").strip()
                if diagnostic:
                    print(diagnostic, file=sys.stderr)

        actual_bytes = raw_path.stat().st_size if raw_path.exists() else 0
        if exit_code != 0 or actual_bytes != expected_bytes or "WARNING: Failed to" in diagnostic:
            raise RuntimeError(
                f"Captura USB inválida. rtl_sdr.exe terminou com código 0x{exit_code & 0xffffffff:08X} "
                f"e {actual_bytes}/{expected_bytes} bytes. Confira o diagnóstico acima."
            )

        print(f"Captura concluída. {sample_count} amostras I/Q recebidas.", flush=True)
        iq = np.empty(sample_count, dtype=np.complex64)
        rotation = _channel_rotation(block_size)
        with raw_path.open("rb") as raw_file:
            for start in range(0, sample_count, block_size):
                block = iq[start : start + block_size]
                _unpack_iq(raw_file.read(2 * len(block)), block, rotation, start)
        return iq


def capture_rtl_iq(frequency_hz, seconds, block_size, *, device, gain_db, ppm, executable=None):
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
    if executable is None:
        executable = "rtl_sdr.exe" if sys.platform == "win32" else "rtl_sdr"
    command = [
        executable, "-d", device, "-f", str(tuned_hz), "-s", str(FS_RF),
        "-g", str(gain_db), "-p", str(ppm), "-n", str(sample_count + 1),
    ]
    if sys.platform == "win32":
        return _capture_windows(command, sample_count, block_size)

    command.append("-")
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
                    block = iq[start : start + block_size]
                    _unpack_iq(raw, block, rotation, start)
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
