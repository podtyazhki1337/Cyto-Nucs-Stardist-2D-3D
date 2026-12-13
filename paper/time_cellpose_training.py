"""Training speed of Cellpose 3D / Cellpose-SAM 3D on the spheroid (the training hours of the Supplement).

Runs the baseline's own script (run_cellpose3d.py or run_cellpose_sam3d.py, its arguments after the script path) until
the training of its first level ends: the plane cache and setup, then --epochs of Cellpose's train_seg; writes
cache_and_setup_seconds, train_seconds, seconds_per_epoch and the training's peak GPU allocation to OUTPUT and stops
before the val search. The full training is about cache_and_setup + full_epochs x seconds_per_epoch per level.
Usage: python paper/time_cellpose_training.py OUTPUT SCRIPT [script arguments], e.g.
  python paper/time_cellpose_training.py timing/cp3d.json baselines/cellpose/run_cellpose3d.py --name timing_cp3d --epochs 10 ...
Run it with nothing else on the GPU.
"""
import json
import runpy
import sys
import time
from pathlib import Path

if len(sys.argv) < 3 or sys.argv[1] in ('-h', '--help'):
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
output, script, argv = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
if '--torchvision-stub' in argv:      # as run_cellpose_sam3d.py does, but before cellpose (and so torchvision) is imported
    sys.path.insert(0, str(Path(script).resolve().parent / 'torchvision_stub'))
from cellpose import train  # noqa: E402

started = time.time()
original = train.train_seg


class Done(Exception):
    pass


def timed(*args, **kwargs):
    import torch
    t1 = time.time()
    torch.cuda.reset_peak_memory_stats()
    result = original(*args, **kwargs)
    t2 = time.time()
    epochs = kwargs.get('n_epochs')
    info = dict(script=script, argv=argv, level=kwargs.get('model_name'), cache_and_setup_seconds=t1 - started,
                train_seconds=t2 - t1, epochs=epochs, nimg_per_epoch=kwargs.get('nimg_per_epoch'),
                batch_size=kwargs.get('batch_size'), seconds_per_epoch=(t2 - t1) / epochs if epochs else None,
                gpu_peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(info, indent=1))
    print('[cellpose training timing]', json.dumps(info), flush=True)
    raise Done


train.train_seg = timed
sys.argv = [script] + argv
sys.path[:0] = [str(Path(script).resolve().parent), str(Path(__file__).resolve().parents[1] / 'baselines'),
                str(Path(__file__).resolve().parents[1])]          # as running the script itself from the code root
try:
    runpy.run_path(script, run_name='__main__')
except Done:
    pass
