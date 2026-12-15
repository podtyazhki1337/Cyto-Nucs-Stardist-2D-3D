"""Cellpose-SAM (Pachitariu et al. 2025; Cellpose 4, the 'cpsam' model: SAM's ViT-L image encoder with Cellpose's flow
output) as a foundation-model baseline on a 2D dataset of one file per image with two nested levels, as run_cellpose.py
does for Cellpose 3: one model per level, either the pretrained generalist 'cpsam' as it is (--pretrained-only) or
fine-tuned from it on the training split. The predicted labels go to <basedir>/<name>/predictions/<split>/<level>/ and
are scored with score_predictions.py in the CytoNucs env, like every other method.

  - inputs: the nucleus model sees the nucleus channel alone, the cell model the cytoplasm and nucleus channels
    (--cell-channels / --nucleus-channel in Cellpose's 1 = red, 2 = green, 3 = blue, as run_cellpose.py); Cellpose-SAM
    is trained to be invariant to the order of its input channels; images normalised by Cellpose (percentiles 1 / 99);
  - training: Cellpose 4's train_seg with its fine-tuning recipe (AdamW, learning rate 5e-5 with warm-up, weight decay
    0.1, crops of 256 px), --epochs epochs of --nimg-per-epoch crops drawn with replacement, batch --batch; unknown label
    65535: background; images without objects stay as background examples (min_train_masks 0, as run_cellpose.py);
  - thresholds (cellprob, flow) of every level chosen on the val split by the AP over IoU 0.5..0.95 of the pooled
    counts, the grid of run_cellpose.py; no diameter (Cellpose-SAM is run at the image's own scale).
  - --torchvision-stub: puts torchvision_stub/ first on the path. segment_anything imports torchvision for SamPredictor
    and its automatic mask generator, which Cellpose-SAM never calls; an env whose torchvision does not load with its
    torch (the plantseg env of this machine) runs with the stand-in instead.

Usage (an env with cellpose 4):
  python run_cellpose_sam.py --data DIR --name NAME --gpu 0 --cell-channels 1 3 --nucleus-channel 3 [--split test]
  python run_cellpose_sam.py --data DIR --name NAME --gpu 0 --cell-channels 1 3 --nucleus-channel 3 --pretrained-only
  python run_cellpose_sam.py --data DIR --name NAME --gpu 0 --cell-channels 1 3 --nucleus-channel 3 --predict-only --split holdout
then (CytoNucs env):  python score_predictions.py --data DIR --predictions <basedir>/<name>/predictions --split test
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--data', required=True)
parser.add_argument('--name', required=True)
parser.add_argument('--gpu', default=None,
                    help='GPU index, sets CUDA_VISIBLE_DEVICES (default: CUDA_VISIBLE_DEVICES of the '
                         'environment, else 0); "" runs on the CPU')
parser.add_argument('--inner', default='nucleus')
parser.add_argument('--outer', default='cytoplasm')
parser.add_argument('--cell-channels', type=int, nargs=2, required=True, help='channels [cytoplasm, nucleus] (1=R 2=G 3=B)')
parser.add_argument('--nucleus-channel', type=int, required=True)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--nimg-per-epoch', type=int, default=800)
parser.add_argument('--batch', type=int, default=4)
parser.add_argument('--learning-rate', type=float, default=5e-5)
parser.add_argument('--weight-decay', type=float, default=0.1)
parser.add_argument('--split', nargs='+', default=['test'])
parser.add_argument('--limit', type=int, default=0, help='first N images of every split only (smoke tests)')
parser.add_argument('--pretrained-only', action='store_true', help="no fine-tuning: the pretrained 'cpsam' model")
parser.add_argument('--predict-only', action='store_true',
                    help='no training: the models and settings of <basedir>/<name>/training.json predict --split')
parser.add_argument('--torchvision-stub', action='store_true', help='load torchvision_stub/ instead of torchvision (see above)')
parser.add_argument('--basedir', default='runs/cellpose')
parser.add_argument('--seed', type=int, default=0,
                    help="0: Cellpose's own sampling (it seeds numpy with the epoch number); k > 0 offsets those seeds by "
                         "k * 1000003 and seeds torch with k, as run_cellpose.py")
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = (args.gpu if args.gpu is not None
                                      else os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
if args.torchvision_stub:
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'torchvision_stub'))

import numpy as np
import tifffile
import torch
from cellpose import metrics, models, train

UNKNOWN = 65535
TAUS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
CELLPROB, FLOW = (-1.0, 0.0, 1.0), (0.4, 0.6)
DATA, OUT = Path(args.data), Path(args.basedir) / args.name
if args.seed:
    _numpy_seed = np.random.seed
    np.random.seed = lambda seed=None: _numpy_seed(None if seed is None else (int(seed) + args.seed * 1000003) % 2 ** 32)
    torch.manual_seed(args.seed)
LEVELS = {args.outer: [c - 1 for c in args.cell_channels], args.inner: [args.nucleus_channel - 1]}


def names(split):
    found = sorted(p.name for p in (DATA / split / 'images').iterdir() if p.suffix.lower() in ('.tif', '.tiff'))
    return found[:args.limit] if args.limit else found


def channels(image, level):
    """The input channels of a level, float32: (H, W, C), or (H, W) for one channel (Cellpose 4.0.5 stacks an
    (H, W, 1) image into four dimensions when it pads it to three channels)."""
    picked = LEVELS[level]
    image = np.asarray(image)[..., picked if len(picked) > 1 else picked[0]]
    return np.ascontiguousarray(image.astype(np.float32))


def labels(split, level, name):
    y = tifffile.imread(DATA / split / f'{level}_masks' / name).astype(np.int64)
    return np.where(y == UNKNOWN, 0, y).astype(np.int32)


def pooled_ap(truth, predicted):
    _, tp, fp, fn = metrics.average_precision(truth, predicted, threshold=TAUS)
    tp, fp, fn = (np.asarray(v).sum(axis=0) for v in (tp, fp, fn))
    return float(np.mean(tp / np.maximum(tp + fp + fn, 1)))


def predict(model, image, level, cellprob, flow):
    x = channels(image, level)
    masks = model.eval(x, channel_axis=-1 if x.ndim == 3 else None, cellprob_threshold=cellprob, flow_threshold=flow,
                       normalize=True)[0]
    return np.asarray(masks)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from importlib.metadata import version
    info = dict(name=args.name, data=str(DATA), seed=args.seed, pretrained_only=args.pretrained_only, levels={},
                model='cpsam', cellpose=version('cellpose'), torch=torch.__version__, torchvision_stub=args.torchvision_stub,
                recipe=None if args.pretrained_only else dict(epochs=args.epochs, nimg_per_epoch=args.nimg_per_epoch,
                                                             batch=args.batch, learning_rate=args.learning_rate,
                                                             weight_decay=args.weight_decay))
    val_images = [tifffile.imread(DATA / 'val' / 'images' / n) for n in names('val')]
    gpu = torch.cuda.is_available()
    chosen = {}
    for level in LEVELS:
        started = time.time()
        torch.cuda.reset_peak_memory_stats() if gpu else None
        model = models.CellposeModel(gpu=gpu, pretrained_model='cpsam')
        path = None
        if not args.pretrained_only:
            train_names = names('train')
            x = [channels(tifffile.imread(DATA / 'train' / 'images' / n), level) for n in train_names]
            y = [labels('train', level, n) for n in train_names]
            path = train.train_seg(model.net, train_data=x, train_labels=y, channel_axis=-1 if x[0].ndim == 3 else None,
                                   normalize=True,
                                   n_epochs=args.epochs, nimg_per_epoch=args.nimg_per_epoch, batch_size=args.batch,
                                   learning_rate=args.learning_rate, weight_decay=args.weight_decay, min_train_masks=0,
                                   save_path=str(OUT), model_name=level)[0]
            del x, y
            model = models.CellposeModel(gpu=gpu, pretrained_model=str(path))
        hours = (time.time() - started) / 3600
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if gpu else None
        truth = [labels('val', level, n) for n in names('val')]
        scores = {}
        for cellprob in CELLPROB:
            for flow in FLOW:
                scores[(cellprob, flow)] = pooled_ap(truth, [predict(model, x, level, cellprob, flow) for x in val_images])
        best = max(scores, key=scores.get)
        chosen[level] = (model, best)
        info['levels'][level] = dict(channels=[c + 1 for c in LEVELS[level]], training_hours=hours, gpu_peak_mem_gb=peak,
                                     cellprob_threshold=best[0], flow_threshold=best[1],
                                     val_ap={f'{c}_{f}': v for (c, f), v in scores.items()},
                                     parameters=int(sum(p.numel() for p in model.net.parameters())),
                                     weights='cpsam' if path is None else str(path))
        print(level, json.dumps({k: v for k, v in info['levels'][level].items() if k != 'val_ap'}), flush=True)
    info['seconds'] = predict_splits(chosen)
    (OUT / 'training.json').write_text(json.dumps(info, indent=2, default=str))
    print('->', OUT / 'predictions')


def predict_splits(chosen):
    """Labels of every level for the images of --split into <OUT>/predictions/<split>/<level>/; seconds per image."""
    timing = {}
    for split in args.split:
        for name in names(split):
            image = tifffile.imread(DATA / split / 'images' / name)
            started = time.time()
            for level, (model, (cellprob, flow)) in chosen.items():
                labels_ = predict(model, image, level, cellprob, flow)
                (OUT / 'predictions' / split / level).mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(OUT / 'predictions' / split / level / name, labels_.astype(np.uint16), photometric='minisblack',
                                 compression='zlib')
            timing[f'{split}/{name}'] = time.time() - started
    return timing


def weights_path(spec):
    """The weights of a level in training.json: absolute as written by training, or relative to the run folder
    (e.g. a downloaded model). A missing file is an error: Cellpose would fall back to its default model."""
    path = Path(spec['weights'])
    path = path if path.is_absolute() else OUT / path
    if not path.is_file():
        raise FileNotFoundError(f'weights not found: {path}')
    return str(path)


def predict_only():
    """--predict-only: the models of training.json with their chosen settings."""
    info = json.loads((OUT / 'training.json').read_text())
    gpu = torch.cuda.is_available()
    chosen = {level: (models.CellposeModel(gpu=gpu, pretrained_model=weights_path(spec)),
                      (spec['cellprob_threshold'], spec['flow_threshold'])) for level, spec in info['levels'].items()}
    seconds = predict_splits(chosen)
    path = OUT / 'predict_seconds.json'
    previous = json.loads(path.read_text()) if path.is_file() else {}
    path.write_text(json.dumps({**previous, **seconds}, indent=1))
    print('->', OUT / 'predictions')


if __name__ == '__main__':
    predict_only() if args.predict_only else main()
