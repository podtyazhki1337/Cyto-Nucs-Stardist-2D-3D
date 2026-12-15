"""Console output of CytoNucs.

Two levels:
  normal (default)  configuration and model settings, gradient norms, one line per epoch, validation results with
                    thresholds and quality gates, calibration and optimisation, warnings;
  debug             also the internal diagnostics: tiling, proposal and refinement counts, per-volume scores,
                    reporting-only metrics, the Keras model summary, TensorFlow's C++ messages (except the timer
                    warning of the autotuner, hundreds of identical lines, which is dropped at both levels).
Choose debug with train_cytonucs.py --verbose, or with CYTONUCS_LOG=debug in the environment (any script). The
scoring and prediction scripts (predict.py, evaluate_blocks.py, score_*.py) print one line per image or split.
Training epochs and validation show a progress bar, also in a log file (see progress(); CYTONUCS_PROGRESS=0: none).
"""
import atexit
import logging
import os
import sys
import threading

_level = 'debug' if os.environ.get('CYTONUCS_LOG', '').strip().lower() == 'debug' else 'normal'
_warned = set()
_stderr_tty = None          # whether stderr was a terminal before filter_native_stderr() replaced it by a pipe

# Messages of TensorFlow's and XLA's C++ code that TF_CPP_MIN_LOG_LEVEL does not reach (absl logging): duplicate
# plugin registration at import, XLA start-up, and the autotuner's timer warning during training. Harmless. Info lines
# of absl ('I0000 ...': devices created, cuDNN loaded) are dropped as well; warnings and errors otherwise pass.
NATIVE_NOISE = (
    b'Delay kernel timed out: measured time has sub-optimal accuracy',
    b'Unable to register cuDNN factory', b'Unable to register cuBLAS factory', b'Unable to register cuFFT factory',
    b'All log messages before absl::InitializeLog() is called are written to STDERR',
    b'XLA service 0x', b'StreamExecutor device (', b'Compiled cluster using XLA',
    b'computation_placer.cc', b'cuda_executor.cc', b'TF-TRT Warning',
)
_NOISE_STARTS = (b'E0000', b'W0000', b'I0000', b'WARNING: All log messages', b'20')


DEBUG_NOISE = (b'Delay kernel timed out: measured time has sub-optimal accuracy',)


def _is_noise(line):
    if _level == 'debug':
        return any(n in line for n in DEBUG_NOISE)
    return line.lstrip(b'\r').startswith(b'I0000 ') or any(n in line for n in NATIVE_NOISE)


def set_verbose(verbose=True):
    """Switch to the debug level (also for subprocesses, through CYTONUCS_LOG)."""
    global _level
    _level = 'debug' if verbose else 'normal'
    os.environ['CYTONUCS_LOG'] = _level


def verbose():
    return _level == 'debug'


def debug(*args, **kwargs):
    """print() that prints only at the debug level."""
    if _level == 'debug':
        print(*args, **kwargs)


def every_tenth(index, total):
    """For per-volume progress lines: True for about one volume in ten (and the last), for every volume if debug."""
    return _level == 'debug' or (index + 1) % max(1, total // 10) == 0 or index + 1 >= total


def warn_once(key, *args, **kwargs):
    """print() a warning once per process (every time at the debug level)."""
    if _level == 'debug' or key not in _warned:
        _warned.add(key)
        print(*args, **kwargs)


def progress(iterable=None, **kwargs):
    """tqdm progress bar (steps, rate, time left, loss) on standard output, the stream of the other lines of a run
    (gradient norms, epoch lines), so they stay in order. On a terminal it is redrawn in place; when the output goes to
    a pipe or a file (`... | tee run.log`, `> run.log`) it is redrawn at most every PROGRESS_LOG_SECONDS, 100 columns
    wide, so a log stays small and `tail -f` / tmux still show it moving. CYTONUCS_PROGRESS=0 turns the bars off."""
    from tqdm import tqdm
    tty = os.isatty(1)
    off = os.environ.get('CYTONUCS_PROGRESS', '').strip().lower() in ('0', 'off', 'false', 'no')
    kwargs.setdefault('file', sys.stdout)
    kwargs.setdefault('disable', off)
    kwargs.setdefault('leave', _level == 'debug')
    if tty:                                 # sys.stdout may be the run's console tee: take the terminal's width
        import shutil
        kwargs.setdefault('ncols', shutil.get_terminal_size().columns)
    else:
        kwargs.setdefault('mininterval', PROGRESS_LOG_SECONDS)
        kwargs.setdefault('ncols', 100)
        try:                                # whole lines at once (the console tee of a training run does the same)
            sys.stdout.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass
    return tqdm(iterable, **kwargs)


PROGRESS_LOG_SECONDS = 5.0


def filter_native_stderr():
    """Drop the NATIVE_NOISE lines (at the debug level only DEBUG_NOISE) from everything written to stderr (file
    descriptor 2, so also the C++ libraries). Other output passes unchanged, progress bars at once; tracebacks are
    forwarded before the process exits. Call it before TensorFlow is imported."""
    global _stderr_tty
    if _stderr_tty is not None:
        return
    try:
        sys.stderr.flush()
        tty = os.isatty(2)
        real = os.dup(2)
        read_end, write_end = os.pipe()
        os.dup2(write_end, 2)
        os.close(write_end)
    except OSError:
        return
    _stderr_tty = tty

    def pump():
        pending = b''
        with os.fdopen(read_end, 'rb', buffering=0) as source:
            while True:
                chunk = source.read(65536)
                if not chunk:
                    break
                pending += chunk
                *lines, pending = pending.split(b'\n')
                out = b''.join(line + b'\n' for line in lines if not _is_noise(line))
                if pending and not pending.lstrip(b'\r').startswith(_NOISE_STARTS):
                    out, pending = out + pending, b''      # a progress bar or a prompt: show it now
                if out:
                    os.write(real, out)
        if pending and not _is_noise(pending):
            os.write(real, pending)

    thread = threading.Thread(target=pump, name='stderr-filter', daemon=True)
    thread.start()

    def restore():
        try:
            sys.stderr.flush()
        except (OSError, ValueError):
            pass
        os.dup2(real, 2)                # closes the pipe's last write end: the pump reads the rest and stops
        thread.join(timeout=5)

    atexit.register(restore)


def quiet_startup(verbose_flag=False):
    """Call before TensorFlow is imported. At the normal level, hide TensorFlow's C++ start-up messages (plugin
    registration, CPU features, XLA) and known harmless Python warnings; at both levels drop the timer warning of
    the autotuner."""
    if verbose_flag:
        set_verbose()
    filter_native_stderr()
    if _level == 'debug':
        return
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')     # C++ info and warnings; errors stay visible
    import warnings
    warnings.filterwarnings('ignore', message='pkg_resources is deprecated')
    warnings.filterwarnings('ignore', message='Converting sparse IndexedSlices')


def quiet_libraries():
    """At the normal level, hide library warnings that do not concern the user (matplotlib clipping of RGB data,
    tf.function retracing)."""
    if _level == 'debug':
        return
    logging.getLogger('matplotlib').setLevel(logging.ERROR)
    try:
        import tensorflow as tf
        tf.get_logger().setLevel(logging.ERROR)
    except ImportError:
        pass
