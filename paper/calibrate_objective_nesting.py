"""The baselines at the matched calibration (paper/calibrate_objective.py) with CytoNucs' two nesting filters added to
their budget: inference.inner_min_inside_outer and inference.outer_min_inner_share, applied to the baseline's two
label maps as CytoNucs' inference applies them (cytonucs_inference.keep_outer_with_inner, then keep_inner_inside_outer;
grid 0 / 0.1 / 0.25 / 0.5, 0 = off, as paper/operating_points.py). Objective as calibrate_objective.py: 1/2 linked JTPR
at IoU 0.5 + 1/2 mean AP of the two levels, links by overlap as the scorers.

No new inference on val: the search reads the val predictions that `calibrate_objective.py grid` saved
(CAL/val/<level>/<setting>/<name>). It is the coordinate search of paper/operating_points.py (rounds over the setting of
the inner level, the setting of the outer level and the two filters; MIN_GAIN and MAX_ROUNDS of
recal_single_level_pairs.py), started from calibrate_objective.py's chosen pair with the filters off, so its starting
value is that of CAL/chosen.json (checked). The filters act on the raw label maps, then the ignored regions are removed,
as the scorers do.

  search           --cal CAL --data DATA --out OUT      -> OUT/chosen_nesting.json
  repredict-setup  --cal CAL --out OUT                  when the search moved a level's setting: OUT/repredict/
                   {settings,chosen}.json for `calibrate_objective.py predict` (exit code 3 when nothing moved)
  apply            --cal CAL --out OUT --split S...     the chosen filters on the predictions of the splits
                   (CAL/predictions, or OUT/repredict/predictions when the settings moved) -> OUT/predictions/<split>

Usage (from the repository root; CAL is the --out folder of calibrate_objective.py, DATA its --data):
  python paper/calibrate_objective_nesting.py search --cal CAL --data DATA --out OUT [--workers 4]
  python paper/calibrate_objective_nesting.py repredict-setup --cal CAL --out OUT
  python paper/calibrate_objective.py predict --method M --out OUT/repredict --gpu 0 --split test -- <arguments of CAL>
  python paper/calibrate_objective_nesting.py apply --cal CAL --out OUT --split test
  python score_predictions.py --data DATA --predictions OUT/predictions --split test --output OUT/scores.json
"""
import argparse
import contextlib
import io
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))         # paper/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root: the CytoNucs modules
import recal_single_level_pairs as rp  # noqa: E402

FILTER_GRID = (0.0, 0.1, 0.25, 0.5)
FILTERS = ('inner_min_inside_outer', 'outer_min_inner_share')
STATE = {}


def filtered(inner_labels, outer_labels, f):
    from cytonucs_inference import keep_inner_inside_outer, keep_outer_with_inner
    shares = SimpleNamespace(**f)
    cells, _ = keep_outer_with_inner(shares, inner_labels, outer_labels)
    nuclei, _ = keep_inner_inside_outer(shares, inner_labels, cells)
    return nuclei, cells


def read(level, setting, name):
    import tifffile
    return tifffile.imread(Path(STATE['cal']) / 'val' / level / setting / name)


def score_image(task):
    from cytonucs_calibration import match_counts
    from cytonucs_inference import compute_jtpr
    from score_hierarchy import without_ignored
    index, settings = task
    name = STATE['names'][index]
    gt, truths, ignore = STATE['gt'][index]
    inner, outer = STATE['levels']
    out = []
    for s in settings:
        a, b = filtered(read(inner, s['inner'], name), read(outer, s['outer'], name), s['filters'])
        if ignore and ignore.get(inner) is not None:
            a = without_ignored(a, ignore[inner])
        if ignore and ignore.get(outer) is not None:
            b = without_ignored(b, ignore[outer])
        with contextlib.redirect_stdout(io.StringIO()):
            _, d = compute_jtpr(a, b, gt[inner], gt[outer], iou_thresh=0.5, assignments_gt=truths[f'{inner}_{outer}'])
        out.append((match_counts(gt[inner], a), match_counts(gt[outer], b), int(d['joint_tp']), int(d['total_pairs'])))
    return out


def evaluate(pool, settings):
    from cytonucs_calibration import ap_of
    res = pool.map(score_image, [(i, settings) for i in range(len(STATE['names']))], chunksize=1)
    rows = []
    for k in range(len(settings)):
        ap_in = ap_of(sum(r[k][0] for r in res))
        ap_out = ap_of(sum(r[k][1] for r in res))
        jtpr = sum(r[k][2] for r in res) / max(sum(r[k][3] for r in res), 1)
        rows.append(dict(objective=0.5 * jtpr + 0.5 * (ap_in + ap_out) / 2, jtpr=jtpr, ap_inner=ap_in, ap_outer=ap_out))
    return rows


def search(args):
    import multiprocessing
    from score_hierarchy import ground_truth
    cal = Path(args.cal)
    info = json.loads((cal / 'settings.json').read_text())
    start_pair = json.loads((cal / 'chosen.json').read_text())
    inner, outer = info['levels']
    data = Path(args.data) / 'val'
    names = sorted(p.name for p in (data / 'images').iterdir() if p.suffix.lower() in ('.tif', '.tiff'))
    assert len(names) == start_pair['val_images'], (len(names), start_pair['val_images'])
    STATE.update(cal=str(cal), levels=(inner, outer), names=names,
                 gt=[ground_truth(data, n, [inner, outer], [(inner, outer)]) for n in names])
    grids = dict(inner=list(info['settings'][inner]), outer=list(info['settings'][outer]),
                 **{k: list(FILTER_GRID) for k in FILTERS})
    current = dict(inner=start_pair['chosen'][inner], outer=start_pair['chosen'][outer], filters={k: 0.0 for k in FILTERS})
    start_settings = json.loads(json.dumps(current))
    trace, started = [], time.time()
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        start = evaluate(pool, [current])[0]
        if abs(start['objective'] - start_pair['objective']['objective']) > 1e-9:
            raise SystemExit(f"start {start['objective']} != {cal / 'chosen.json'} {start_pair['objective']['objective']}")
        best = start
        print(f'{cal.name}: start {current} -> {start}', flush=True)
        for round_ in range(rp.MAX_ROUNDS):
            changed = False
            for key in ('inner', 'outer') + FILTERS:
                values = grids[key]
                settings = []
                for v in values:
                    s = json.loads(json.dumps(current))
                    if key in FILTERS:
                        s['filters'][key] = v
                    else:
                        s[key] = v
                    settings.append(s)
                rows = evaluate(pool, settings)
                now = current['filters'][key] if key in FILTERS else current[key]
                here = next(r for v, r in zip(values, rows) if v == now)
                k = int(np.argmax([r['objective'] for r in rows]))
                trace.append(dict(round=round_, key=key, values=values, rows=rows, before=now))
                if rows[k]['objective'] > here['objective'] + rp.MIN_GAIN:
                    print(f"round {round_} {key}: {now} -> {values[k]}, objective {here['objective']:.4f} -> "
                          f"{rows[k]['objective']:.4f} ({time.time() - started:.0f} s)", flush=True)
                    if key in FILTERS:
                        current['filters'][key] = values[k]
                    else:
                        current[key] = values[k]
                    best, changed = rows[k], True
                else:
                    best = here
            if not changed:
                break
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = dict(cal=str(cal), levels=[inner, outer], table2=dict(settings=start_settings, objective=start),
                  chosen=current, values={inner: info['settings'][inner][current['inner']],
                                          outer: info['settings'][outer][current['outer']]},
                  objective=best,
                  settings_changed=(current['inner'], current['outer']) != (start_settings['inner'], start_settings['outer']),
                  val_images=len(names), grids=grids, seconds=round(time.time() - started), trace=trace)
    (out / 'chosen_nesting.json').write_text(json.dumps(result, indent=1, default=float))
    print(f"chosen {current}: {start['objective']:.4f} -> {best['objective']:.4f} -> {out / 'chosen_nesting.json'}")


def repredict_setup(args):
    cal, out = Path(args.cal), Path(args.out)
    ch = json.loads((out / 'chosen_nesting.json').read_text())
    if not ch['settings_changed']:
        print('the settings of calibrate_objective.py are kept: no new predictions needed')
        sys.exit(3)
    inner, outer = ch['levels']
    d = out / 'repredict'
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(cal / 'settings.json', d / 'settings.json')
    (d / 'chosen.json').write_text(json.dumps(dict(levels=[inner, outer],
                                                   chosen={inner: ch['chosen']['inner'], outer: ch['chosen']['outer']},
                                                   values=ch['values'], note='calibrate_objective_nesting.py: settings '
                                                   'of the search with the nesting filters'), indent=1))
    print('->', d)


def apply(args):
    import tifffile
    cal, out = Path(args.cal), Path(args.out)
    ch = json.loads((out / 'chosen_nesting.json').read_text())
    inner, outer = ch['levels']
    src = (out / 'repredict' / 'predictions') if ch['settings_changed'] else (cal / 'predictions')
    for split in args.split:
        dst = out / 'predictions' / split
        for level in (inner, outer):
            (dst / level).mkdir(parents=True, exist_ok=True)
        names = sorted(p.name for p in (src / split / inner).iterdir())
        for name in names:
            a, b = filtered(tifffile.imread(src / split / inner / name), tifffile.imread(src / split / outer / name),
                            ch['chosen']['filters'])
            for level, lab in ((inner, a), (outer, b)):
                tifffile.imwrite(dst / level / name, lab.astype(np.uint16 if lab.max(initial=0) < 65536 else np.uint32),
                                 photometric='minisblack', compression='zlib')
        print('->', dst, len(names), 'images from', src / split, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=('search', 'repredict-setup', 'apply'))
    p.add_argument('--cal', required=True, help='the --out folder of paper/calibrate_objective.py')
    p.add_argument('--out', required=True)
    p.add_argument('--data', help='search: the dataset folder (with val/)')
    p.add_argument('--split', nargs='+', default=['test'])
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    dict(search=search, apply=apply, **{'repredict-setup': repredict_setup})[args.step](args)


if __name__ == '__main__':
    main()
