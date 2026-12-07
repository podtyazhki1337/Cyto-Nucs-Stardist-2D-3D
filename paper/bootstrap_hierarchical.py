"""Hierarchical bootstrap of the paper's comparisons (Supplement, Table S12): every iteration resamples the test units
(whole images; TissueNet: whole experiments, the source acquisitions of its tiles) and the training seeds of every
method (three seeds each, drawn with replacement). The value of a method in an iteration is the mean over its drawn
seeds of the pooled AP (mean over IoU 0.50..0.95 of TP / (TP + FP + FN)) and the linked JTPR (joint TP / annotated
pairs) of the resampled units. Reported: the point estimate (all units, mean of the seeds) with its 95 % interval
(2.5 / 97.5 percentiles of B iterations) for every method, and the difference reference minus each method with its
interval.
  - comparisons (different trainings, e.g. CytoNucs against a baseline): the seeds of the two methods are drawn
    independently;
  - ablations (each against the reference of the same training seed): the seeds are drawn as pairs.

The per-image counts are the `records` of the score files of score_hierarchy.py and score_predictions.py, so nothing
is scored again. paper/bootstrap_images.py is the simpler variant with the seeds fixed.

The analyses, their score files and their order are given by a JSON spec. One random generator (spec `seed`) serves
all analyses in their order, so a spec reproduces its intervals exactly. `paper/bootstrap_hierarchical/` holds the
specs of the paper: `table_s12.json` (CytoNucs against StarDist, HydraStarDist, Cellpose 3 and InstanSeg, and the
ablations) and `table_s12_cellpose_sam.json` (the Cellpose-SAM rows). Their paths are relative to --root, the
folder holding `cytonucs/<run>/` (`cytonucs/` = the output.basedir of the CytoNucs runs) and `analysis/...` (the
outputs of paper/calibrate_objective.py --out, paper/recal_single_level_pairs.py, ...); the "made_by" field of each
row says how its file is made; {s} is the seed suffix ('', _s1, _s2)
and {split} the split. The "clusters" files (the TissueNet metadata with the experiment of every tile) are relative to
--data-root. Change the paths to your layout.

Spec:
  {"seed": 20261127, "analyses": [
     {"dataset": "tissuenet", "split": "test",
      "clusters": {"files": ["data/TissueNet/cytonucs/tissuenet_val_all.json", "data/TissueNet/cytonucs/tissuenet.json"],
                   "key": "experiment", "unit": "experiments"},          # optional; without it: whole images
      "reference": {"label": "CytoNucs", "files": ["cytonucs/tissuenet_e7_b32{s}/hierarchy_{split}.json"], "key": null},
      "comparisons": [{"label": "...", "files": [...], "key": "{split}"}],  # key: the split key of a score_predictions file
      "ablations": [{"label": "...", "files": [...], "key": null}]}]}
  ("files" with {s} expand to the three seeds; a list of three paths is used as it is.)

Usage: python paper/bootstrap_hierarchical.py --spec paper/bootstrap_hierarchical/table_s12.json --root RUNS \\
           [--data-root .] --output OUT_DIR [--b 10000]
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = ('', '_s1', '_s2')


def records(path, split):
    d = json.loads(Path(path).read_text())
    x = d.get(split) if isinstance(d.get(split), dict) else d
    if x.get('split', split) != split:
        raise ValueError(f'{path}: split {x.get("split")} != {split}')
    return x['records']


def arrays(recs):
    """Per image: TP, FP, FN (images x 2 levels x (tp, fp, fn) x taus) and joint TP / pairs, in name order."""
    recs = sorted(recs, key=lambda r: r['name'])
    c = np.array([[[r['levels'][lv][k] for k in ('tp', 'fp', 'fn')] for lv in ('nucleus', 'cytoplasm')] for r in recs], np.int64)
    j = np.array([[r['pairs']['nucleus_cytoplasm']['joint_tp'], r['pairs']['nucleus_cytoplasm']['pairs']] for r in recs], np.int64)
    return [r['name'] for r in recs], c, j


def metrics(c, j, weights):
    """AP nucleus, AP cell, JTPR of the images counted with `weights` (B x images)."""
    s = np.einsum('bi,ilkt->blkt', weights, c)
    ap = (s[:, :, 0] / np.maximum(s[:, :, 0] + s[:, :, 1] + s[:, :, 2], 1)).mean(-1)
    jj = weights @ j
    return np.column_stack([ap[:, 0], ap[:, 1], jj[:, 0] / np.maximum(jj[:, 1], 1)])


def expand(files):
    return [files[0].replace('{s}', s) for s in SEEDS] if len(files) == 1 and '{s}' in files[0] else list(files)


def load(root, method, split):
    """{seed index: (names, counts, joint)} of the seeds whose score file exists and has records."""
    out = {}
    for seed, path in enumerate(expand(method['files'])):
        p = Path(root) / path.format(split=split)
        if p.is_file():
            key = method.get('key')
            try:
                out[seed] = arrays(records(p, key.format(split=split) if key else split))
            except (KeyError, ValueError) as e:
                print('skip', p, e, flush=True)
    return out


def units(analysis, names, data_root):
    """Resampling units: whole images, or groups of images (e.g. the TissueNet experiments); later files win."""
    clusters = analysis.get('clusters')
    if not clusters:
        return 'images', [[i] for i in range(len(names))]
    meta = {}
    for f in clusters['files']:
        meta.update(json.loads((Path(data_root) / f).read_text())['images'])
    by = {}
    for i, n in enumerate(names):
        by.setdefault(meta[n][clusters['key']], []).append(i)
    return clusters.get('unit', clusters['key']), list(by.values())


def seed_values(per_seed, weights):
    """(S, B, 3) metrics of every seed for the image weights (B x images)."""
    return np.stack([metrics(c, j, weights) for _, c, j in per_seed])


def draw(n_seeds, B, rng):
    return rng.integers(0, n_seeds, size=(B, n_seeds))


def hier_mean(values, idx):
    """values (S, B, 3), idx (B, S): mean over the drawn seeds per iteration -> (B, 3)."""
    return values[idx.T, np.arange(values.shape[1])[None, :]].mean(0)


def summarise(point, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return dict(point=point.tolist(), ci_low=lo.tolist(), ci_high=hi.tolist())


def analyse(analysis, root, data_root, B, rng):
    split = analysis['split']
    ref = list(load(root, analysis['reference'], split).values())
    names = ref[0][0]
    unit, members = units(analysis, names, data_root)
    label_ref = analysis['reference']['label']
    out = dict(dataset=analysis['dataset'], split=split, B=B, reference=label_ref, units={})
    idx = rng.integers(0, len(members), size=(B, len(members)))
    w = np.zeros((B, len(names)))
    for u, m in enumerate(members):
        w[:, m] += (idx == u).sum(1)[:, None]
    full = np.ones((1, len(names)))
    ref_full, ref_b = seed_values(ref, full)[:, 0].mean(0), seed_values(ref, w)
    ref_draw = draw(len(ref), B, rng)
    res = {label_ref: dict(seeds=len(ref), **summarise(ref_full, hier_mean(ref_b, ref_draw)))}
    for kind, items in (('comparison', analysis.get('comparisons', [])), ('ablation', analysis.get('ablations', []))):
        for method in items:
            other = load(root, method, split)
            if not other:
                continue
            seeds = sorted(other)
            per = [other[s] for s in seeds]
            if any(x[0] != names for x in per):
                print('skip (other images)', method['label'], split, flush=True)
                continue
            o_full, o_b = seed_values(per, full)[:, 0].mean(0), seed_values(per, w)
            if kind == 'ablation':                  # pairs of the same training seed
                keep = [s for s in seeds if s < len(ref)]
                r_b, o_b2 = ref_b[keep], o_b[[seeds.index(s) for s in keep]]
                d_idx = draw(len(keep), B, rng)
                diff_b = hier_mean(r_b, d_idx) - hier_mean(o_b2, d_idx)
                diff_point = (seed_values([ref[s] for s in keep], full)[:, 0].mean(0)
                              - seed_values([other[s] for s in keep], full)[:, 0].mean(0))
                o_hier = hier_mean(o_b2, d_idx)
            else:                                   # independent trainings
                o_hier = hier_mean(o_b, draw(len(per), B, rng))
                diff_b = hier_mean(ref_b, ref_draw) - o_hier
                diff_point = ref_full - o_full
            res[method['label']] = dict(kind=kind, seeds=len(per), **summarise(o_full, o_hier),
                                        diff=summarise(diff_point, diff_b))
    out['units'][unit] = dict(n=len(members), results=res)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--root', default='.', help='folder the score-file paths of the spec are relative to')
    parser.add_argument('--data-root', default='.', help='folder the "clusters" files are relative to (default: the '
                        'working directory, like dataset_dir of the configs)')
    parser.add_argument('--output', required=True, help='folder for bootstrap_hierarchical.json / .md')
    parser.add_argument('--b', type=int, default=10000)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    rng = np.random.default_rng(spec.get('seed', 20261127))
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    results, lines = [], [f'Hierarchical bootstrap (test units x training seeds), B = {args.b}. Values: AP nucleus / '
                          'AP cytoplasm / linked JTPR, point [95 % interval]; differences: reference minus the method.', '']
    f3 = lambda v, lo, hi: ' / '.join(f'{a:.3f} [{b:.3f}, {c:.3f}]' for a, b, c in zip(v, lo, hi))   # noqa: E731
    for analysis in spec['analyses']:
        r = analyse(analysis, args.root, args.data_root, args.b, rng)
        results.append(r)
        for unit, u in r['units'].items():
            lines += [f"## {r['dataset']} {r['split']}, resampling {unit} ({u['n']}) x seeds", '',
                      '| method | kind | seeds | value | reference minus method |', '|---|---|---|---|---|']
            for label, x in u['results'].items():
                d = x.get('diff')
                lines.append(f"| {label} | {x.get('kind', 'reference')} | {x['seeds']} | {f3(x['point'], x['ci_low'], x['ci_high'])} | "
                             + (f3(d['point'], d['ci_low'], d['ci_high']) if d else '-') + ' |')
            lines.append('')
        print(f"done {r['dataset']} {r['split']}", flush=True)
    (out_dir / 'bootstrap_hierarchical.json').write_text(json.dumps(results, indent=1))
    (out_dir / 'bootstrap_hierarchical.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
