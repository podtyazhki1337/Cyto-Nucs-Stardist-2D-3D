"""External 2D test set of the paper: HeLa Kyoto, 10 confocal images (2048 x 2048, 0.103 um pixels) with the manual
nucleus and cell annotation of three experts (figshare 10.6084/m9.figshare.24982062, "2024_Hollandi-1_2D_images_and_
masks", GPL 3.0+). The models trained on HeLaCytoNuc are applied frozen; nothing of this set is used for training or
for choosing settings except one scale factor (below).

Steps (run from the repository root):

  download  the 30 channel files and the three experts' mask archives (7 GB) into RAW, MD5-checked
  prepare   RAW -> OUT:
              native_expert{1,2,3}/ext/{images,nucleus_masks,cytoplasm_masks}/<Image>.tif  references at native
                  resolution (each expert's manual Labels.tiff, relabelled 1..n)
              input_x<scale>/ext/...   the model input in the convention of HeLaCytoNuc: red = cell stain (C002,
                  Alexa Fluor-488), green = 0, blue = DAPI (C001), each scaled to 0..255 by its own minimum and maximum
                  (C003 is left out); resized by the scale, bilinear with anti-aliasing. Its masks are expert 1
                  resized by nearest neighbour, only so that the baseline runners find a complete split; no score
                  uses them.
              scale.json  scale = HeLaCytoNuc train median nucleus equivalent diameter (every fifth training mask of
                  the cleaned split, as in the paper: 14.88 px) / mean over the experts of their median nucleus
                  equivalent diameter (115.2 px) = 0.1292
  calibrate a copy of a baseline run folder whose thresholds are replaced by the ones chosen for the CytoNucs objective
            (paper/calibrate_objective.py select -> chosen.json; InstanSeg: paper/calibrate_objective_instanseg.py);
            the copy links the weights, so the run folder itself is not written
  score     predictions of every method (each folder holds ext/{nucleus,cytoplasm}/<Image>.tif, and ext/parents/ when
            the method links its own objects) enlarged to 2048 x 2048 by nearest neighbour and scored with
            score_predictions.py against each expert; the mean over the experts per seed, then mean +- sd over the
            seeds; the inter-expert ceiling (each expert's annotation scored against the other two)
  pairs     pair precision / recall / F1 (paper/pair_metrics.py pairs) of the enlarged predictions, per expert, then
            the same means

Predicting the input (see docs/REPRODUCING.md): CytoNucs with predict.py on input_x<scale>/ext/images; the baselines
with their runners' --predict-only --split ext --data OUT/input_x<scale> on a copy of their run folder (--basedir).

Usage:
  python paper/external_hela_kyoto.py download --raw data/HeLaKyoto/raw
  python paper/external_hela_kyoto.py prepare --raw data/HeLaKyoto/raw --out data/HeLaKyoto \\
      --hela data/HeLaCytoNuc/cytonucs_clean
  python paper/external_hela_kyoto.py calibrate --runner cellpose --run runs/cellpose/cp_helacytonuc_clean \\
      --chosen runs/objective/helacytonuc_cellpose/chosen.json --out runs/external_cal/cellpose/cp_helacytonuc_clean
  python paper/external_hela_kyoto.py score --data data/HeLaKyoto --out runs/external/scores \\
      --method "CytoNucs=runs/external/cytonucs_s0,runs/external/cytonucs_s1,runs/external/cytonucs_s2" \\
      --method "Cellpose=runs/cellpose_ext/cp_helacytonuc_clean/predictions,..."
  python paper/external_hela_kyoto.py pairs --data data/HeLaKyoto --out runs/external/pairs --method ... (as score)
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ['Image0013', 'Image0019', 'Image0029', 'Image0031', 'Image0032', 'Image0033', 'Image0034', 'Image0035',
          'Image0036', 'Image0037']
EXPERTS = (1, 2, 3)
NATIVE = (2048, 2048)
KEYS = ('ap_nucleus', 'ap_cytoplasm', 'jtpr_nucleus_cytoplasm')


def _files():
    """(name, url, md5) of the record, from FILES_TSV below."""
    rows = []
    for line in FILES_TSV.strip().splitlines():
        name, fid, md5 = line.split()
        rows.append((name, f'https://ndownloader.figshare.com/files/{fid}', md5))
    return rows


# figshare 10.6084/m9.figshare.24982062: file name, figshare file id, MD5
FILES_TSV = """
Image0013_C001.tif 44001321 7803f4f2aeac9a5dcb0bd455934e8dc5
Image0013_C002.tif 44001324 d66c743548e975f7f6be31c12a19dfc5
Image0013_C003.tif 44001327 0f6a1ef8a3e8175c5e56be7dbd09278a
Image0019_C001.tif 44001330 313f5a886011c8393dbde592b1a9beee
Image0019_C002.tif 44001333 5b8f5d54b5258f900c92cfaebd635e2c
Image0019_C003.tif 44001336 64d13f28baa9e6b8cff6185248d22019
Image0029_C001.tif 44001339 692e5f2e8de25fb06eaf99a7fb412113
Image0029_C002.tif 44001345 1caee9758314c63027eca3c8d188065a
Image0029_C003.tif 44001348 10335abd16ec1a90c9c5e9b41de0edb7
Image0031_C001.tif 44001351 33d1e798406965643fefbbb9f36b2d02
Image0031_C002.tif 44001354 05521dfb74534231608a2d1b4a64cea4
Image0031_C003.tif 44001357 f2bbcfb39b6dd5c01e145c689aabc05a
Image0032_C001.tif 44001360 a4ed4798dccd2962ebbb61a1c10c9fdc
Image0032_C002.tif 44001363 a88c6ba59a22e6f6462790ac7f53d4fa
Image0032_C003.tif 44001366 0701bd491b147e55b069e0d5e60295e1
Image0033_C001.tif 44001369 1a0d53f1c3ed1473c1550b828673de58
Image0033_C002.tif 44001372 bafc594e2cf0dbec2a4e2142fa018580
Image0033_C003.tif 44001375 17d4ffab65f71d42dc85b31dffd35ed1
Image0034_C001.tif 44001378 6f24f71860147d3c83211cbe9e20ec28
Image0034_C002.tif 44001381 d54d7d18cba71bfbe38a3e714c4290f5
Image0034_C003.tif 44001384 736d923fa28b50be8d09b6eeb918b0fa
Image0035_C001.tif 44001387 8118de20fd34fd354a3599f6ab161e60
Image0035_C002.tif 44001390 22442546883d0b0878f619fe0cbb4852
Image0035_C003.tif 44001396 346276518521b19925a1414cd7b2083a
Image0036_C001.tif 44001399 ee8cbf820663fde070a7295f1ca3854d
Image0036_C002.tif 44001402 d0df834cd7c68f5d52bde3d7ad6029c9
Image0036_C003.tif 44001405 e589e945c5936a41581c19aea279536c
Image0037_C001.tif 44001408 306f847c7e3ec0282629f89c7b2eadda
Image0037_C002.tif 44001411 884716e2ad3c0e9f1c6c50fa02643096
Image0037_C003.tif 44001414 b223303d9a907fe4050e8b38995b69ef
mask_expert1.zip 44001432 4a4db6feeef2953bb58da06765e4221d
mask_expert2.zip 44001435 bbed8cf832a26ec850e09893d4cccd6e
mask_expert3.zip 44001441 ded6ed36bbc6bdfe0521273b7281def1
"""


def md5sum(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def download(args):
    raw = Path(args.raw)
    raw.mkdir(parents=True, exist_ok=True)
    for name, url, md5 in _files():
        target = raw / name
        if target.is_file() and md5sum(target) == md5:
            continue
        print('downloading', name, flush=True)
        with urllib.request.urlopen(url) as r, open(target, 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 22)
        if md5sum(target) != md5:
            sys.exit(f'{name}: MD5 differs from the record')
    print('->', raw)


def unit(x):
    x = x.astype(np.float32)
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi <= lo else (x - lo) / (hi - lo)


def expert_masks(raw, expert):
    """{image: {'nucleus': labels, 'cytoplasm': labels}}: the expert's manual annotation (Labels.tiff), relabelled."""
    import tifffile
    from skimage.segmentation import relabel_sequential
    out = {n: {} for n in IMAGES}
    with zipfile.ZipFile(Path(raw) / f'mask_expert{expert}.zip') as z:
        for member in z.namelist():
            if not member.endswith('Labels.tiff'):
                continue
            parts = member.split('/')
            kind = parts[1].lower()                          # 2D_annotation_Cyto_manual / 2D_annotation_Nucleus_manual
            if 'minimal' in kind or 'manual' not in kind:
                continue
            level = 'nucleus' if 'nucleus' in kind else 'cytoplasm'
            image = parts[-2][:9]                             # ImageNNNN_...
            lab = tifffile.imread(io.BytesIO(z.read(member)))
            out[image][level] = relabel_sequential(np.asarray(lab, np.int64))[0].astype(np.uint16)
    for n in IMAGES:
        assert set(out[n]) == {'nucleus', 'cytoplasm'}, (expert, n, list(out[n]))
    return out


def median_diameter(label_images):
    d = []
    for lab in label_images:
        areas = np.bincount(np.asarray(lab).ravel())[1:]
        d += list(np.sqrt(4 * areas[areas > 0] / np.pi))
    return float(np.median(d)), len(d)


def prepare(args):
    import tifffile
    from skimage.transform import resize
    raw, out = Path(args.raw), Path(args.out)
    experts = {k: expert_masks(raw, k) for k in EXPERTS}
    hela_files = sorted((Path(args.hela) / 'train' / 'nucleus_masks').glob('*.tif'))[::5]
    hela, n_hela = median_diameter(tifffile.imread(f) for f in hela_files)
    per_expert = {k: median_diameter(experts[k][n]['nucleus'] for n in IMAGES)[0] for k in EXPERTS}
    scale = hela / mean(per_expert.values())
    info = dict(hela_median_diameter=hela, hela_nuclei=n_hela, expert_median_nucleus_diameter=per_expert,
                scale=scale, rule='HeLaCytoNuc train median nucleus equivalent diameter (every fifth training mask) / '
                              'mean over the experts of their median nucleus equivalent diameter')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'scale.json').write_text(json.dumps(info, indent=1))
    inp = out / f'input_x{scale:.4f}' / 'ext'
    for name in IMAGES:
        cell = unit(tifffile.imread(raw / f'{name}_C002.tif')[..., 1])     # Alexa Fluor-488, rendered in green
        dapi = unit(tifffile.imread(raw / f'{name}_C001.tif')[..., 2])     # DAPI, rendered in blue
        rgb = np.stack([cell, np.zeros_like(cell), dapi], -1)
        for k in EXPERTS:
            ref = out / f'native_expert{k}' / 'ext'
            for sub in ('images', 'nucleus_masks', 'cytoplasm_masks'):
                (ref / sub).mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(ref / 'images' / f'{name}.tif', (rgb * 255).round().astype(np.uint8), photometric='rgb')
            for level in ('nucleus', 'cytoplasm'):
                tifffile.imwrite(ref / f'{level}_masks' / f'{name}.tif', experts[k][name][level], compression='zlib')
        shape = tuple(int(round(s * scale)) for s in rgb.shape[:2])
        for sub in ('images', 'nucleus_masks', 'cytoplasm_masks'):
            (inp / sub).mkdir(parents=True, exist_ok=True)
        small = (resize(rgb, shape + (3,), order=1, anti_aliasing=True) * 255).round().astype(np.uint8)
        tifffile.imwrite(inp / 'images' / f'{name}.tif', small, photometric='rgb')
        for level in ('nucleus', 'cytoplasm'):
            lab = resize(experts[1][name][level], shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.uint16)
            tifffile.imwrite(inp / f'{level}_masks' / f'{name}.tif', lab, compression='zlib')
        print(name, rgb.shape[:2], '->', shape, flush=True)
    print(json.dumps(info, indent=1))
    print('->', out)


# ---------------------------------------------------------------- calibrated copies of baseline runs
def _mirror(src, dst, small=2 * 1024 * 1024):
    """Small files copied, large ones (weights) linked; predictions left out."""
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name.startswith('predictions'):
            continue
        q = dst / p.name
        if q.exists() or q.is_symlink():
            continue
        if p.is_dir():
            _mirror(p, q, small)
        elif p.stat().st_size <= small:
            shutil.copy2(p, q)
        else:
            q.symlink_to(p.resolve())


def _rewrite(path, update):
    data = json.loads(path.read_text())
    update(data)
    if path.is_symlink():
        path.unlink()
    path.write_text(json.dumps(data, indent=1))


def calibrate(args):
    """--runner stardist: --run is the run of one level (call it for the nucleus and the cytoplasm model, --level);
    hsd: thresholds1 (cell, branch 1) and thresholds2 (nucleus); cellpose / cpsam: training.json per level;
    instanseg: training.json seed / mask thresholds."""
    run, out = Path(args.run).resolve(), Path(args.out)
    chosen = json.loads(Path(args.chosen).read_text())
    if args.runner == 'cpsam':
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run / 'training.json', out / 'training.json')
        weights = lambda level: str(run / 'models' / level)              # noqa: E731
    else:
        _mirror(run, out)
        weights = None
    if args.runner == 'stardist':
        _rewrite(out / 'thresholds.json', lambda d: d.update(prob=float(chosen['values'][args.level])))
    elif args.runner == 'hsd':
        _rewrite(out / 'thresholds1.json', lambda d: d.update(prob=float(chosen['values']['cytoplasm'])))
        _rewrite(out / 'thresholds2.json', lambda d: d.update(prob=float(chosen['values']['nucleus'])))
    elif args.runner in ('cellpose', 'cpsam'):
        def update(d):
            for level, (cellprob, flow) in chosen['values'].items():
                spec = d['levels'][level]
                spec['cellprob_threshold'], spec['flow_threshold'] = float(cellprob), float(flow)
                if weights:
                    spec['weights'] = weights(level)
        _rewrite(out / 'training.json', update)
    elif args.runner == 'instanseg':
        c = chosen['chosen']
        _rewrite(out / 'training.json', lambda d: d.update(seed_threshold=float(c['seed_threshold']),
                                                           mask_threshold=float(c['mask_threshold'])))
    print('->', out)


# ---------------------------------------------------------------- scoring
def methods_of(specs):
    """--method "LABEL=FOLDER,FOLDER,..." -> {label: [folders]} (one folder per training seed)."""
    out = {}
    for spec in specs:
        label, folders = spec.split('=', 1)
        out[label] = [Path(f) for f in folders.split(',') if f]
    return out


def enlarge(src, dst):
    """<src>/ext labels -> <dst>/ext, nearest neighbour to 2048 x 2048; links (parents/) copied."""
    import tifffile
    from skimage.transform import resize
    src, dst = Path(src) / 'ext', Path(dst) / 'ext'
    for level in ('nucleus', 'cytoplasm'):
        (dst / level).mkdir(parents=True, exist_ok=True)
        for f in sorted((src / level).iterdir()):
            target = dst / level / f.name
            if not target.exists():
                lab = tifffile.imread(f)
                big = resize(lab, NATIVE, order=0, preserve_range=True, anti_aliasing=False).astype(lab.dtype)
                tifffile.imwrite(target, big, compression='zlib')
    if (src / 'parents').is_dir():
        shutil.copytree(src / 'parents', dst / 'parents', dirs_exist_ok=True)


def native_copies(data, out, methods):
    """Enlarged copies of every method's predictions under OUT/native/<label>/<seed index>, plus every expert's
    annotation as a prediction (for the inter-expert ceiling)."""
    jobs = []
    for label, folders in methods.items():
        for i, folder in enumerate(folders):
            dst = out / 'native' / label.replace(' ', '_') / f's{i}'
            enlarge(folder, dst)
            jobs.append((label, i, dst))
    for j in EXPERTS:
        root = out / 'native' / 'expert' / f'expert{j}' / 'ext'
        root.mkdir(parents=True, exist_ok=True)
        for level in ('nucleus', 'cytoplasm'):
            link = root / level
            if not link.exists():
                link.symlink_to((Path(data) / f'native_expert{j}' / 'ext' / f'{level}_masks').resolve())
    return jobs


def _env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='', TF_CPP_MIN_LOG_LEVEL='3')


def mean_sd(per_seed, keys):
    return ([mean(p[k] for p in per_seed) for k in keys],
            [stdev(p[k] for p in per_seed) if len(per_seed) > 1 else None for k in keys])


def table(lines_head, rows):
    return '\n'.join(lines_head + rows) + '\n'


def score(args):
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = native_copies(data, out, methods_of(args.method))
    work = [(label, i, k, pred, out / 'scores' / f"{label.replace(' ', '_')}_s{i}_expert{k}.json")
            for label, i, pred in jobs for k in EXPERTS]
    work += [('expert', j, k, out / 'native' / 'expert' / f'expert{j}', out / 'scores' / f'expert{j}_vs_expert{k}.json')
             for j in EXPERTS for k in EXPERTS if j != k]
    (out / 'scores').mkdir(exist_ok=True)

    def run(job):
        label, i, k, pred, target = job
        if not target.is_file():
            subprocess.run([sys.executable, str(ROOT / 'score_predictions.py'), '--data', str(data / f'native_expert{k}'),
                            '--predictions', str(pred), '--split', 'ext', '--jtpr-ious', '0.3', '0.7',
                            '--output', str(target)], check=True, stdout=subprocess.DEVNULL, env=_env())
        return job, json.loads(target.read_text())['ext']
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, work))
    by = {}
    for (label, i, k, _, _), s in results:
        by.setdefault(label, {}).setdefault(i, {})[k] = s
    keys = KEYS + ('jtpr_iou0.3_nucleus_cytoplasm', 'jtpr_iou0.7_nucleus_cytoplasm')
    summary, rows = {}, []
    for label, seeds in by.items():
        per_seed = [{key: mean(seeds[i][k][key] for k in seeds[i]) for key in keys} for i in sorted(seeds)]
        m, sd = mean_sd(per_seed, keys)
        summary[label] = dict(per_seed=per_seed, mean=m, sd=sd)
        rows.append(f'| {label} | {len(per_seed)} | ' + ' | '.join(
            f'{a:.3f}' + (f' ± {b:.3f}' if b is not None else '') for a, b in zip(m, sd)) + ' |')
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    text = ('External HeLa Kyoto (10 images): mean over the three experts per seed, then mean ± sd over the seeds; '
            '"expert": the six ordered expert pairs (inter-expert ceiling).\n\n' +
            table(['| Method | seeds | AP nucleus | AP cytoplasm | linked JTPR | JTPR IoU 0.3 | JTPR IoU 0.7 |',
                   '|---|---|---|---|---|---|---|'], rows))
    (out / 'summary.md').write_text(text)
    print(text)


def pairs(args):
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    methods = methods_of(args.method)
    jobs = native_copies(data, out, methods)
    per = {}
    for k in EXPERTS:
        target = out / f'expert{k}'
        if not (target / 'pairs.json').is_file():
            cmd = [sys.executable, str(ROOT / 'paper' / 'pair_metrics.py'), 'pairs', '--data', str(data / f'native_expert{k}'),
                   '--split', 'ext', '--output', str(target)]
            for label, i, pred in jobs:
                cmd += ['--method', f'{label} s{i}={pred}']
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env=_env(), cwd=ROOT)
        per[k] = json.loads((target / 'pairs.json').read_text())['methods']
    keys = ('pair_precision', 'pair_recall', 'pair_f1')
    summary, rows = {}, []
    for label, folders in methods.items():
        per_seed = [{key: mean(per[k][f'{label} s{i}']['rates'][key] for k in EXPERTS) for key in keys}
                    for i in range(len(folders))]
        m, sd = mean_sd(per_seed, keys)
        summary[label] = dict(per_seed=per_seed, mean=m, sd=sd)
        rows.append(f'| {label} | {len(per_seed)} | ' + ' | '.join(
            f'{a:.3f}' + (f' ± {b:.3f}' if b is not None else '') for a, b in zip(m, sd)) + ' |')
    (out / 'pairs_summary.json').write_text(json.dumps(summary, indent=1))
    text = ('External HeLa Kyoto, pair metrics: mean over the three experts per seed, then mean ± sd over the seeds.\n\n' +
            table(['| Method | seeds | pair precision | pair recall (JTPR) | pair F1 |', '|---|---|---|---|---|'], rows))
    (out / 'pairs_summary.md').write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='step', required=True)
    p = sub.add_parser('download'); p.add_argument('--raw', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--raw', required=True); p.add_argument('--out', required=True)
    p.add_argument('--hela', required=True, help='the cleaned HeLaCytoNuc dataset (its train nucleus masks give the scale)')
    p = sub.add_parser('calibrate')
    p.add_argument('--runner', required=True, choices=('stardist', 'hsd', 'cellpose', 'cpsam', 'instanseg'))
    p.add_argument('--run', required=True); p.add_argument('--chosen', required=True); p.add_argument('--out', required=True)
    p.add_argument('--level', choices=('nucleus', 'cytoplasm'), help='stardist: the level of this run')
    for name in ('score', 'pairs'):
        p = sub.add_parser(name)
        p.add_argument('--data', required=True, help='OUT of prepare'); p.add_argument('--out', required=True)
        p.add_argument('--method', action='append', required=True, help='"LABEL=FOLDER,FOLDER,..." (one folder per seed)')
        p.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    dict(download=download, prepare=prepare, calibrate=calibrate, score=score, pairs=pairs)[args.step](args)


if __name__ == '__main__':
    main()
