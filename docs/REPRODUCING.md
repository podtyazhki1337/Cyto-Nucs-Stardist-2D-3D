# Reproducing the paper, step by step

This page lists every step from the public data to the numbers of the paper: environment, data, training,
scoring, baselines and analyses. All commands run from the repository root; with Docker, put `docker/run.sh` in
front of a command (`docker/run.sh python train_cytonucs.py ...`).

- [1. Environment](#1-environment)
- [2. Data](#2-data)
- [3. Train the CytoNucs models](#3-train-the-cytonucs-models)
- [4. Score the CytoNucs models](#4-score-the-cytonucs-models)
- [5. Baselines](#5-baselines)
- [6. Analyses of the paper](#6-analyses-of-the-paper)
- [7. Shortcut: the released models](#7-shortcut-the-released-models)

## 1. Environment

Docker image `podtyazhki1337/cytonucs` (CytoNucs, StarDist, HydraStarDist), or a Python 3.10 environment with
`pip install -r requirements.txt` (exact versions: `docker/constraints.txt`). The baselines need their own
environments: Cellpose 3 (`pip install cellpose==3.*`), Cellpose-SAM (`pip install cellpose==4.*`, 4.0.5 tested),
InstanSeg (`pip install instanseg-torch`, 0.1.2 tested), nnU-Net v2 (`pip install nnunetv2`, 2.6.4 tested).

Hardware of the paper: one NVIDIA RTX A5000 (24 GB) per run, 16 CPU cores, 93 GB of host memory shared by up to
three runs. With less GPU memory, see "Memory" in [CONFIGURATION.md](CONFIGURATION.md#what-to-set-for-your-data).

## 2. Data

Download and convert the datasets as in the README ([Datasets of the paper](../README.md#datasets-of-the-paper));
the configurations expect them under `data/`. The exact image lists of every split are in `dataset_prep/splits/`
(TissueNet, HeLaCytoNuc cleaned, BBBC020, KiTS23); compare them with your conversion.

Extra datasets used by some experiments:

```bash
# HeLa-MRC-5 spheroid, partial annotation (Figure 5): nuclei annotated in 50 / 20 / 5 training cells, e.g.
python dataset_prep/sparse_annotation.py --dataset data/Cytonucs_Emese_Hela/patches_split_hela_xy2 \
    --output data/Cytonucs_Emese_Hela/patches_split_hela_xy2_k20 --cells 20 --seed 0
# (the paper's other two draws: --seed 1 / 2 into folders ending _s1 / _s2)
# nuclei and cells annotated in different training blocks
python dataset_prep/hide_level_by_blocks.py --help
# synthetic three-level volumes, with the variants of reduced annotation: download from Hugging Face
hf download Podtyazhki1337/cytonucs-synthetic --repo-type dataset --local-dir data/Cytonucs_Synthetic
```

**Spheroid block cross-validation** (Supplement). Fold 0 is the split of the paper; folds 1-3 move the test blocks
(`dataset_prep/hela_spheroid_cv/fold<N>.json`). Build each fold as the paper's split:

```bash
for N in 1 2 3; do
  O=data/Cytonucs_Emese_Hela/cv/fold$N
  python dataset_prep/make_spatial_split_patches.py --image data/Cytonucs_Emese_Hela/images \
      --nucleus-mask data/Cytonucs_Emese_Hela/nuc_masks --cytoplasm-mask data/Cytonucs_Emese_Hela/cyto_masks \
      --output $O/patches_split_hela --blocks dataset_prep/hela_spheroid_cv/fold$N.json
  python dataset_prep/add_train_regions.py --dataset $O/patches_split_hela
  python dataset_prep/downscale_split.py --dataset $O/patches_split_hela --output $O/patches_split_hela_xy2
done
```

## 3. Train the CytoNucs models

One command per model; the configuration names the data and the run folder (`runs/<name>/`):

```bash
python train_cytonucs.py configs/<name>.json
```

Training ends with the calibration of the inference settings on the validation split; nothing else is needed before
scoring. A stopped run continues with `training.resume_from_checkpoint` set to its last
`runs/<name>/weights_epoch_<N>.weights.h5`.

**Seeds.** The paper reports means over three training seeds. Seed 0 is each configuration as it is
(`training.seed` 42). For seeds 1 and 2, copy the configuration and change `training.seed` to 1 / 2,
`experiment.name` to `<name>_s1` / `<name>_s2` and `inference.checkpoint_path` accordingly. With partial annotation,
seed N also uses the annotation draw N (`data.dataset_dir` ending in `_s1`, `_s2`).

| Paper item | Configurations | Training time per run (RTX A5000, sum of the epoch times) |
|---|---|---|
| 2D comparison (Figure 3) | `tissuenet_e7_b32`, `helacytonuc_e7_clean`, `bbbc020_e7` | 16-18 h |
| Spheroid (Figure 4) | `a1_syn_pre2` first (synthetic pretraining, 40 epochs), then `e_zaug` | 2 h + 22 h |
| Spheroid from scratch, full resolution | `p_all`, `cyto_fullres` | 5.5 h; 24 h |
| Spheroid cross-validation | `e_zaug_cv1`, `e_zaug_cv2`, `e_zaug_cv3` (after `a1_syn_pre2`) | 17 h each |
| KiTS23 (Figure 4) | `kits_e8` | 44 h (600 epochs) |
| Three levels, synthetic (Figure 5) | `h3l_syn`, `syn_drop_l3_rerun`, `syn_sparse_l3`, `syn_drop_l2`, `syn_sparse_l2_l3`, `h3l_syn_2l` | 3-6 h |
| Partial annotation, spheroid (Figure 5) | `p_all`, `p_k50_s0`, `p_k20_s0`, `p_k5_s0`, `p_two`, `p_cells_only` | 3-6 h |
| Ablations, separate networks (Figure 6) | `helacytonuc_e7_clean_{nomask,k1,nonest,nuc_only,cells_only}`, `tissuenet_e7_b32_{nonest,nuc_only,cells_only}`, `e_zaug_{nuc_only,cells_only}` | 9-20 h (2D); 11 h (3D) |

The paper reports these synthetic configurations trained with the code of this repository. On Hugging Face, their
runs are `h3l_syn_rerun`, `syn_drop_l3_rerun`, `syn_sparse_l3_rerun`, `syn_drop_l2_rerun`, `syn_sparse_l2_l3_rerun`
and `h3l_syn_2l_rerun` (seed 0), with `syn_drop_l3_nonest`, the other arm of the nesting-loss ablation. They use the
same configurations, except that `h3l_syn_2l` ran its full validation only at epoch 120
(`evaluation.eval_dice_every` and `evaluation.min_eval_epoch` 120). `configs/README.md` lists all configurations,
including the development of the recipe.

The synthetic pretraining can be downloaded instead of trained: this puts its epoch 40 and its geometry where `e_zaug`,
`e_zaug_cv1`-`3` and the single-level spheroid models look for them (`training.init_weights`).

```bash
hf download Podtyazhki1337/cytonucs --include "a1_syn_pre2/*" --local-dir runs
```

## 4. Score the CytoNucs models

**2D test splits** (per-image records, AP, linked JTPR, the reasons of missed pairs, the HydraStarDist-paper metrics):

```bash
python score_hierarchy.py --config configs/helacytonuc_e7_clean.json \
    --weights runs/helacytonuc_e7_clean/weights_best.weights.h5 --split test \
    --output runs/helacytonuc_e7_clean/hierarchy_test.json --predictions runs/helacytonuc_e7_clean/predictions_test
```

- HeLaCytoNuc: `--split test` (hand-drawn) and `--split test_cellprofiler`.
- TissueNet: `--split test` and `--split holdout` (the additional tiles of the validation pool not used for
  validation).
- BBBC020: the paper uses the settings calibrated on the validation split for the reported operating point:

  ```bash
  python calibrate_inference.py --config configs/bbbc020_e7.json --weights runs/bbbc020_e7/weights_best.weights.h5 \
      --output runs/bbbc020_e7/calibrated.json
  # copy "values" of calibrated.json into the inference section of a copy of the configuration, then
  python score_hierarchy.py --config bbbc020_e7_calibrated.json --weights runs/bbbc020_e7/weights_best.weights.h5 \
      --split test --output runs/bbbc020_e7/hierarchy_test_recal.json
  ```

**Spheroid**: whole held-out blocks, predicted over the full depth and scored against the full-resolution annotation:

```bash
python evaluate_blocks.py --config configs/e_zaug.json --weights runs/e_zaug/weights_best.weights.h5 \
    --splits test val --output runs/e_zaug/blocks.json
```

**KiTS23**: `score_hierarchy.py --config configs/kits_e8.json ... --split test` (add `--resume` for the long 3D run).

**Synthetic three-level models**: scored at their last epoch,
`--weights runs/<name>/weights_final.weights.h5 --split test`. `paper/chain_recall.py` gives the whole-chain recall.

**Separate single-level networks**: score each with `--predictions`, put the two label folders side by side
(`<folder>/test/nucleus`, `<folder>/test/cytoplasm`) and pair them by overlap with
`score_predictions.py --data DATA --predictions <folder> --split test`.

The score files keep one record per image, so the bootstrap intervals and the other analyses below read them
without predicting again.

## 5. Baselines

Every baseline trains on the same splits and is scored with `score_predictions.py` (or `run_fullres.py --score` /
`run_cellpose3d.py --score` on the spheroid blocks). Each script prints its options with `--help`. Channels:
TissueNet nucleus channel 2, membrane channel 3; HeLaCytoNuc and BBBC020 nucleus channel 3, cell channel 1.

```bash
# StarDist, one model per level, CytoNucs' crop budget (2D)
python baselines/stardist3d/run_files.py --help
# HydraStarDist and HydraStarDist+WBR
python baselines/hydrastardist/run_hsd.py --help
# Cellpose 3 and Cellpose-SAM, fine-tuned per level (2D and 3D)
python baselines/cellpose/run_cellpose.py --help
python baselines/cellpose/run_cellpose_sam.py --help
python baselines/cellpose/run_cellpose3d.py --help          # spheroid blocks
python baselines/cellpose/run_cellpose3d_files.py --help    # KiTS23
# InstanSeg, one model for nuclei and cells
python baselines/instanseg/run_instanseg.py --help
# StarDist-3D on the spheroid blocks (U-Net; --mix-from / --init-from for the synthetic recipe)
python baselines/stardist3d/run_fullres.py --help
# nnU-Net on KiTS23
python baselines/nnunet/prepare_kits.py --help
```

**Matched calibration** (the baselines' calibrated operating points of the 2D comparison): each baseline's thresholds are chosen on the validation
split for the objective of CytoNucs (half linked JTPR, half mean AP), then the test split is predicted with them:

```bash
python paper/calibrate_objective.py grid --method cellpose --out runs/objective/helacytonuc_cellpose --gpu 0 -- \
    --data data/HeLaCytoNuc/cytonucs_clean --name cp_helacytonuc_clean --cell-channels 1 3 --nucleus-channel 3
python paper/calibrate_objective.py select --out runs/objective/helacytonuc_cellpose --data data/HeLaCytoNuc/cytonucs_clean
python paper/calibrate_objective.py predict --method cellpose --out runs/objective/helacytonuc_cellpose --gpu 0 \
    --split test test_cellprofiler -- --data data/HeLaCytoNuc/cytonucs_clean --name cp_helacytonuc_clean \
    --cell-channels 1 3 --nucleus-channel 3
python score_predictions.py --data data/HeLaCytoNuc/cytonucs_clean --predictions runs/objective/helacytonuc_cellpose/predictions \
    --split test test_cellprofiler --jtpr-ious 0.3 0.7 --output runs/objective/helacytonuc_cellpose/scores.json
```

`--method` is `stardist`, `hsd`, `cellpose` or `cpsam`; InstanSeg has its own script,
`paper/calibrate_objective_instanseg.py`.

The same calibration with CytoNucs' two nesting filters added to the baseline's budget
(`paper/calibrate_objective_nesting.py`) reuses the saved val predictions of the grid; the test split is predicted
again only when the search moves a level's setting (`repredict-setup` exits with code 3 when it does not):

```bash
python paper/calibrate_objective_nesting.py search --cal runs/objective/helacytonuc_cellpose \
    --data data/HeLaCytoNuc/cytonucs_clean --out runs/objective_nesting/helacytonuc_cellpose
python paper/calibrate_objective_nesting.py repredict-setup --cal runs/objective/helacytonuc_cellpose \
    --out runs/objective_nesting/helacytonuc_cellpose \
  && python paper/calibrate_objective.py predict --method cellpose --out runs/objective_nesting/helacytonuc_cellpose/repredict \
    --gpu 0 --split test test_cellprofiler -- <the arguments of the grid>
python paper/calibrate_objective_nesting.py apply --cal runs/objective/helacytonuc_cellpose \
    --out runs/objective_nesting/helacytonuc_cellpose --split test test_cellprofiler
python score_predictions.py --data data/HeLaCytoNuc/cytonucs_clean --predictions runs/objective_nesting/helacytonuc_cellpose/predictions \
    --split test test_cellprofiler --jtpr-ious 0.3 0.7 --output runs/objective_nesting/helacytonuc_cellpose/scores.json
```

The trained baselines of the paper (seed 0) are on Hugging Face,
[Podtyazhki1337/cytonucs-baselines](https://huggingface.co/Podtyazhki1337/cytonucs-baselines).

### External HeLa Kyoto test set

The HeLaCytoNuc models are applied frozen to 10 HeLa Kyoto images annotated by three experts. Model weights and
inference thresholds are those fixed on HeLaCytoNuc; one scale factor, derived from the experts' nuclear annotation
(0.1292), is applied to the input of all methods.

```bash
python paper/external_hela_kyoto.py download --raw data/HeLaKyoto/raw          # 7 GB, MD5-checked
python paper/external_hela_kyoto.py prepare --raw data/HeLaKyoto/raw --out data/HeLaKyoto \
    --hela data/HeLaCytoNuc/cytonucs_clean                                  # writes scale.json, input_x0.1292/
# CytoNucs, each seed
python predict.py --config configs/helacytonuc_e7_clean.json --weights runs/helacytonuc_e7_clean/weights_best.weights.h5 \
    --input data/HeLaKyoto/input_x0.1292/ext/images --output runs/external/cytonucs_s0/ext
# a baseline at its own settings: its runner on a copy of its run folder (the predictions go into the copy)
mkdir -p runs/external_own/cellpose && cp -r runs/cellpose/cp_helacytonuc_clean runs/external_own/cellpose/
python baselines/cellpose/run_cellpose.py --data data/HeLaKyoto/input_x0.1292 --basedir runs/external_own/cellpose \
    --name cp_helacytonuc_clean --cell-channels 1 3 --nucleus-channel 3 --predict-only --split ext
# the same baseline at the matched-calibration thresholds
python paper/external_hela_kyoto.py calibrate --runner cellpose --run runs/cellpose/cp_helacytonuc_clean \
    --chosen runs/objective/helacytonuc_cellpose/chosen.json --out runs/external_cal/cellpose/cp_helacytonuc_clean
# scores at native resolution against each expert, with the inter-expert ceiling; pair precision / F1
python paper/external_hela_kyoto.py score --data data/HeLaKyoto --out runs/external/scores \
    --method "CytoNucs=runs/external/cytonucs_s0,runs/external/cytonucs_s1,runs/external/cytonucs_s2" \
    --method "Cellpose=runs/external_own/cellpose/cp_helacytonuc_clean/predictions,..."
python paper/external_hela_kyoto.py pairs --data data/HeLaKyoto --out runs/external/pairs --method ...
```

The StarDist (`run_files.py --predictions DIR`), HydraStarDist (`run_hsd.py --predictions DIR`), InstanSeg and
Cellpose-SAM runners are used the same way (`--split ext`, `--data data/HeLaKyoto/input_x0.1292`).

## 6. Analyses of the paper

`paper/README.md` maps every further analysis to its script: matched-calibration operating points of joint and
separate networks, bootstrap intervals, pair precision / F1 and the states of the annotated pairs, the nucleus / cell
readouts, the nesting statistics of the datasets, inference time and memory, KiTS23 gates and nesting.

The hierarchical bootstrap of the Supplement (Table S12) resamples the test images (TissueNet: whole experiments) and
the three training seeds of every method; it reads only the score files:

```bash
mkdir -p paper_runs/analysis                                           # the layout of the specs, see below
ln -s ../runs paper_runs/cytonucs                                      # CytoNucs runs (sections 3-4)
ln -s ../../runs/objective paper_runs/analysis/objective_calibration   # baselines, matched calibration (section 5)
python paper/bootstrap_hierarchical.py --spec paper/bootstrap_hierarchical/table_s12.json \
    --root paper_runs --output paper_runs/analysis/bootstrap_hierarchical
python paper/bootstrap_hierarchical.py --spec paper/bootstrap_hierarchical/table_s12_cellpose_sam.json \
    --root paper_runs --output paper_runs/analysis/bootstrap_hierarchical_cpsam
```

The specs list every score file relative to `--root`:

- `cytonucs/<run>/hierarchy_<split>.json`: the `--output` of `score_hierarchy.py` (section 4; BBBC020:
  `hierarchy_test_recal.json`);
- `analysis/objective_calibration/<dataset>_<method>/scores.json`: the baselines at matched calibration (section 5,
  one folder per dataset, method and seed, e.g. `helacytonuc_cellpose`, `helacytonuc_cellpose_s1`);
- `analysis/single_level_recal/<dataset>/paired_pairrecal.json`: the separate networks recalibrated with
  `paper/recal_single_level_pairs.py`;
- the two prompt ablations of HeLaCytoNuc, scored with `score_hierarchy.py` and a copy of the configuration:
  `cytonucs/helacytonuc_e7_clean/hierarchy_<split>_ownparents.json` (`inference.outer_from_inner_prompts` false)
  and `analysis/nucprompts/helacytonuc_e7_clean/nucprompts/hierarchy_<split>.json` (`inference.outer_own_prompts`
  false).

The `made_by` field of each row says how its file is made. Edit the paths for another layout. Rows whose score files
are missing are skipped.

## 7. Shortcut: the released models

Released checkpoints (seed 0 of each recipe) are on Hugging Face with the configuration they were trained with and
their calibrated inference settings. Released checkpoints reproduce the individual runs listed in the model card.
Tables reporting mean ± SD require all three training seeds.

```bash
hf download Podtyazhki1337/cytonucs --include "helacytonuc_e7_clean/*" --local-dir models
python score_hierarchy.py --config models/helacytonuc_e7_clean/config.json \
    --weights models/helacytonuc_e7_clean/weights_best.weights.h5 --split test
```

The model card lists the folders and their test scores. GPU runs are not bit-identical (cuDNN chooses the
convolution algorithms per input shape), so scores computed again can differ from the card in the third decimal.
