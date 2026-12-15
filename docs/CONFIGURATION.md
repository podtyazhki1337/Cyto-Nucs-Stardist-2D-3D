# Configuration of CytoNucs

A run is described by one JSON file with the sections `experiment`, `data`, `model`, `training`, `inference`,
`loss_weights`, `loss_params`, `augmentation`, `evaluation`, `gpu_config` and `output`. This page explains how a
configuration is read, which template to start from, what to change for your data, and what every option of the
templates does.

- [How a configuration is read](#how-a-configuration-is-read)
- [Start from a template](#start-from-a-template)
- [What to set for your data](#what-to-set-for-your-data)
- [Option reference](#option-reference)
- [Settings of the method (not in the templates)](#settings-of-the-method-not-in-the-templates)
- [Options kept off in the paper](#options-kept-off-in-the-paper)
- [How the paper's configurations differ from the templates](#how-the-papers-configurations-differ-from-the-templates)

## How a configuration is read

`train_cytonucs.py`, `predict.py`, `score_hierarchy.py` and `evaluate_blocks.py` read a configuration in four steps
(`cytonucs_config.read_config`):

1. **Your file.** Every key you set is used as it is.
2. **Settings of the method** (`METHOD_SETTINGS` in `cytonucs_config.py`): architecture details, optimiser and
   learning-rate schedule, augmentation, mask assembly and calibration grids. They are the same in every run of the
   paper and fill every key your file leaves out. **Settings that depend on the dimensionality** (`NDIM_SETTINGS`,
   e.g. Z flips in 3D) are filled the same way. A file that sets such a key keeps its value, and a notice line
   (`config: sets method settings to other values: ...`) lists them; this is expected for the older configurations
   of the paper.
3. **Settings read from the training data** (`cytonucs_data_settings.py`), only for keys your file leaves out:
   - `model.levels`: the `<level>_masks` folders of `train/`, inner level first;
   - `model.n_channel_in`: the channels of the first training image;
   - `training.partial_annotation`: whether some training image lacks the mask of a level;
   - `training.unknown_label`: 65535 when it occurs in the training masks (sparse annotation);
   - `data.pool_size`: how many training images are kept in memory (as many as fit into 15 % of the host memory).

   A key that is present, even as `null`, switches its detection off. The derived values are written to
   `geometry.json` of the run, so the checkpoint is read back with the same settings.
4. **Settings calibrated after training.** Inference settings that are `"auto"` (the default for the proposal and
   mask thresholds, the quality and size gates and the nesting filters) are chosen on the validation split at the end
   of training. They are stored next to the weights (`weights_best.weights.h5.inference.json`) and used whenever these
   weights are loaded. A number in the configuration replaces the calibrated value.

Keys of older versions that no longer exist are dropped with a notice (`config: no longer used, ignored: ...`).

## Start from a template

| Template | Recipe | Use for |
|---|---|---|
| `config_cytonucs_2d.json` | the final 2D recipe of the paper (`configs/helacytonuc_e7_clean.json`): U-Net of base width 64, 32 crops of 256 x 256 per step, 400 epochs, Polar IoU and IoU-aware probability target | 2D images, two nested levels |
| `config_cytonucs.json` | the 3D recipe of the spheroid models trained from scratch (`configs/p_all.json`): U-Net of base width 32, 2 crops of 16 x 160 x 160 per step, 200 epochs | 3D volumes, two nested levels |

Both templates give exactly the settings of their source configuration of the paper (checked by building both
model configurations); only the experiment name, the data folder and the data-specific keys (`data.pool_size`, `model.levels`, `model.n_channel_in`,
`training.partial_annotation`, `training.unknown_label`, `training.train_region_crops`,
`training.annotated_anchor_share`) are left to you or to the data. The 3D template sets six method settings as the spheroid runs did (elastic
deformation 5 / 10, containment margin 1, assignment distance 25, 3 training volumes in the full validation, border 1),
so it prints one notice line listing them; that is expected.

Training times on one NVIDIA RTX A5000 (24 GB), sum of the epoch times: 16-18 h for the 2D recipe (400 epochs),
about 5.5 h for the 3D recipe (200 epochs), 17-22 h for 1000 epochs in 3D (`e_zaug` and its cross-validation folds).
[REPRODUCING.md](REPRODUCING.md#3-train-the-cytonucs-models) gives the time of every run.

## What to set for your data

1. `experiment.name`: the run folder is `output.basedir/experiment.name` (default `runs/<name>`). Set
   `inference.checkpoint_path` to `runs/<name>/weights_best.weights.h5` as well, so the scoring scripts find the
   weights without `--weights`.
2. `data.dataset_dir`: the dataset in the layout of the README (`train/`, `val/`, `test/`, each with `images/` and
   `<level>_masks/`). `val/` is needed: the checkpoint and the inference settings are chosen on it.
3. `gpu_config.visible_devices`: the GPU index (`"0"`) when `CUDA_VISIBLE_DEVICES` is not set; the environment
   variable wins (`CUDA_VISIBLE_DEVICES=2 python train_cytonucs.py ...` runs on GPU 2). `""` runs on the CPU (slow).
4. **Object scale and crop size.** The crop should hold whole objects of the outer level with some context. The
   paper trains on 256 x 256 crops for cells whose median largest radius is 16 px (TissueNet), 35 px (HeLaCytoNuc)
   and 122 px (BBBC020); `geometry.json` of a run reports these radii (`median_max_dist_*`). For much larger cells,
   downscale the images (as the paper does for the spheroid, `dataset_prep/downscale_split.py`) or enlarge the crop
   and set `inference.refinement_patch_size` to the same size.
5. **3D.** `model.anisotropy` is the Z : Y : X voxel aspect of the volume, the Z step over the XY pixel size (the
   spheroid: 3.7 um / 0.287 um at half XY resolution, `[12.87, 1, 1]`; `[25.75, 1, 1]` at full resolution). Take it
   from the voxel size, not from the shape of the objects. The ray directions and the scale of the objects are
   measured on the training masks at the start of training; the anisotropy seeds them, sets which axes the mask
   refinement pools (`model.refinement_pool: auto`; also the U-Net with `model.unet_pool_schedule: null`) and weights
   Z in the distances of the neighbour-cell prompts and in the peak search of the losses. With few Z planes, keep Z unpooled
   in the first and last levels as in the template (`[[1, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]]`) and
   `training.train_patch_size[0]` a multiple of 4.
6. **Memory.** `training.image_batch_size` is the number of crops per step. On a GPU smaller than 24 GB, lower it; to
   keep the schedule, keep `training.train_epochs * training.steps_per_epoch` and `training.lr_decay_steps` in the same
   ratio.
7. **Levels other than nucleus and cell.** Name the mask folders after your levels (`mass_masks/`, `kidney_masks/`).
   The inner level takes the role of the nucleus and the outer one that of the cell; every option with `nucleus` or
   `cytoplasm` in its name applies to the inner or the outer level.
8. **Partial annotation.** Mark the unannotated voxels of a level with 65535 in its training masks, or leave out a
   level's mask file for a training image. Both are detected automatically (step 3 above).

## Option reference

Values: the 2D template / the 3D template; a dash means the key is not in that template (it then has the value
given in the column "Otherwise").

### experiment, data, output, gpu_config

| Option | 2D / 3D | Meaning |
|---|---|---|
| `experiment.name` | `my_run` | name of the run; its folder is `output.basedir/experiment.name` |
| `data.dataset_dir` | `data/my_dataset` | dataset folder (layout in the README) |
| `data.repool_freq` | 10 | epochs between two draws of the training images kept in memory (when not all of them fit) |
| `data.pool_size` | from the data | training images kept in memory; `null` or -1: all of them |
| `output.basedir` | `runs` | parent folder of the run folders |
| `gpu_config.visible_devices` | `"0"` | GPU index when `CUDA_VISIBLE_DEVICES` is not set (the variable wins); `""` for the CPU |

### model

| Option | 2D / 3D | Meaning |
|---|---|---|
| `ndim` | 2 / 3 | 2D images or 3D volumes |
| `levels` | from the data | the nested levels, inner first, e.g. `["nucleus", "cytoplasm"]` or `["nucleolus", "nucleus", "cytoplasm"]` (three or more levels run as a chain of adjacent pairs) |
| `n_channel_in` | from the data | image channels |
| `anisotropy` | [1, 1] / [12.87, 1, 1] | voxel aspect Z : Y : X (see above) |
| `nucleus_grid`, `cytoplasm_grid` | [2, 2] / [1, 2, 2] | StarDist output grid of the inner and outer level (subsampling of the probability and ray maps) |
| `unet_n_filter_base` | 64 / 32 | filters of the first U-Net level (doubling per level, depth 4); the 2D template has 44.9 M parameters, the 3D template 34.8 M |
| `unet_pool_schedule` | 2D: [2, 2] per level; 3D: [[1, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]] | pooling of each of the four U-Net levels; `null` derives it from `anisotropy` |
| `unet_kernel_schedule` | 3 x 3 / [1, 3, 3] then 3 x 3 x 3 | convolution kernels of the five U-Net stages; `null` derives them |

### training

| Option | 2D / 3D | Meaning |
|---|---|---|
| `train_patch_size` | [256, 256] / [16, 160, 160] | crop size (Z, Y, X) |
| `image_batch_size` | 32 / 2 | crops per optimisation step |
| `prompts_per_crop` | 3 | prompts per crop and level: each trains the refinement on one object |
| `detector_prompt_slots` | 1 | of these, the last ones always use the model's own detections as prompts (as at inference); the others use them with probability 0.25 from epoch 10 (method settings `predicted_prompt_fraction`, `predicted_prompt_start_epoch`) |
| `train_epochs`, `steps_per_epoch` | 400, 100 / 200, 100 | schedule |
| `lr_decay_steps` | 6667 / 5000 | steps per decay of the learning rate by 0.85 (smooth exponential decay after a 3-epoch warm-up from 3e-4) |
| `fg_crop_prob` | 0.9 | share of the crops centred on an object (the rest at random positions) |
| `object_crop_shares` | — (otherwise `null`) | [inner, outer]: shares of the crops centred on an object of that level; replaces `fg_crop_prob` (KiTS23: [0.4, 0.3], for the small masses) |
| `seed` | 42 | random seed (the paper's seeds are 42, 1 and 2) |
| `train_region_crops` | false | crops anywhere inside the train blocks of a spatially split volume (`train_regions/` of `make_spatial_split_patches.py` + `add_train_regions.py`) instead of the pre-cut tiles |
| `partial_annotation`, `unknown_label` | from the data | sparse annotation (see above): voxels with `unknown_label` leave that level's losses |
| `annotated_anchor_share` | 0.0 | with sparse annotation: share of the object-centred crops placed on objects whose levels are all annotated |
| `init_weights` | null | weights a new run starts from (fine-tuning, e.g. from a synthetic pretraining); not a resume |
| `init_weights_partial` | — (otherwise false) | load `init_weights` by layer name where the shapes agree (another architecture, e.g. a two-level pretraining for a one-level network) |
| `resume_from_checkpoint` | null | `runs/<name>/weights_epoch_<N>.weights.h5` continues a stopped run (optimiser state included) |
| `extra_train_dirs`, `extra_train_share` | [], 0.0 | further training datasets and the share of the steps drawn from them (the spheroid models of the paper: 30 % synthetic volumes) |
| `mask_prompt_fraction`, `mask_prompt_start_epoch` | — (otherwise 0.0, 20) | share of the prompts that also carry the model's own first mask, from that epoch; trains a second refinement pass (`inference.refinement_iterations: 2`) |

### loss_weights and loss_params

The loss is a sum of weighted terms. Every term of the templates is on in the final recipe unless marked.

| Option | 2D / 3D | Term |
|---|---|---|
| `lambda_prob_nucleus`, `lambda_prob_cytoplasm` | 1.0 | StarDist object probability (BCE), inner and outer level |
| `lambda_dist_nucleus`, `lambda_dist_cytoplasm` | 0.2, 0.5 | StarDist ray distances (MAE) |
| `dist_polar_iou_weight` | 1.0 / — (off) | Polar IoU loss on the rays (PolarMask) |
| `prob_iou_aware` | 1.0 / — (off) | IoU-aware probability target: the StarDist target times the Polar IoU of the predicted rays (VarifocalNet); 0 keeps the plain target |
| `nucleus_prob_object_weight`, `cytoplasm_prob_object_weight` | 0.25 | object-balanced probability loss: every object weighs the same, whatever its size |
| `prob_object_peak_weight` | 0.25 | a confident peak per object |
| `object_losses_min_area_from_gate` | true | the object losses skip objects smaller than the calibrated size gate (they are removed at inference anyway) |
| `lambda_nuc_mask`, `lambda_cyto_mask` | 0.4 | prompted refinement masks: cross-entropy plus Lovász (`mask_overlap_loss`, a method setting) |
| `mask_ce_empty_weight` | 0.25 | weight of the cross-entropy for prompts without an object (background prompts) |
| `mask_quality_weight` | 0.1 | quality head: predicted IoU of each mask |
| `mask_quality_rank_weight` | 0.1 | the quality must also order the masks (pairwise ranking) |
| `prompt_consistency_weight` | 0.1 | two prompts on the same object give the same mask |
| `cell_prompt_separation_weight` | 0.1 | prompts on neighbouring cells give different masks |
| `cell_z_dice_weight`, `nucleus_z_dice_weight` | — / 0.1 | 3D: Dice of the masks of two prompts on the same object at different Z |
| `semantic_foreground_weight` | 1.0 | a binary foreground head per level on the decoder features (sharpens the features the refinement reads) |
| `lambda_containment` | 0.1 | the inner level inside the outer one (geometric term, weight `w_containment_geometric` 1.0, plus `w_cyto_support` 0.15: an inner object needs outer probability under it) |
| `lambda_wbr`, `wbr_sigma`, `wbr_warmup_epochs` | 0.15, 1.0, 30 | within-boundary regularisation (after HydraStarDist): inner probability outside the outer objects is penalised; Gaussian smoothing of the outer boundary; linear warm-up of the nesting terms |
| `containment_margin`, `max_assignment_distance` | — / 1.0, 25.0 (otherwise 2D 1.0, 25; 3D 2.0, 50) | tolerance of the containment term (voxels); largest centre distance of a nucleus-cell pair derived by overlap |
| `w_center_separation` | 0.0 | off (keep 0: the code default is 0.2) |

### augmentation

| Option | 2D / 3D | Meaning |
|---|---|---|
| `zoom_range` | null / [0.8, 1.25] | random isotropic zoom of the crops (off for 2D data whose objects all have one scale) |
| `zoom_z_range` | — (otherwise null) | extra zoom of Z only (3D) |
| `elastic_alpha`, `elastic_sigma` | — / 5.0, 10.0 (otherwise 10.0, 20.0) | elastic deformation, applied with probability 0.5 |
| `negative_prompt_prob` | 0.1 | share of the prompts placed on background (they must give an empty mask) |
| `negative_prompt_inside_outer` | — (otherwise 0.0) | share of those placed inside an outer object where no inner object lies (KiTS23 `kits_e9`) |

The other augmentations (flips, rotations, intensity, gamma, noise, blur, prompt jitter) are method settings.

### evaluation

| Option | 2D / 3D | Meaning |
|---|---|---|
| `eval_dice_every`, `min_eval_epoch` | 40, 40 / 20, 20 | full validation (whole validation images, the complete inference) every N epochs from that epoch; its checkpoint metric (half linked JTPR, half mean AP) selects `weights_best.weights.h5` |
| `save_every_n_epochs` | 50 | epoch checkpoint for resuming (only the last one is kept) |
| `fullval_train_volumes` | — / 3 (otherwise 2D 3, 3D 2) | training images scored next to the validation, to see over-fitting |

### inference

| Option | 2D / 3D | Meaning |
|---|---|---|
| `checkpoint_path` | `runs/my_run/weights_best.weights.h5` | weights used by the scoring scripts when `--weights` is not given |
| `prob_thresh_nucleus`, `prob_thresh_cytoplasm` | `auto` | proposal threshold of each level (calibrated) |
| `mask_thresh_nucleus`, `mask_thresh_cytoplasm`, `mask_quality_min` | `auto` | mask threshold and quality / size gates (calibrated) |
| `inner_min_inside_outer`, `outer_min_inner_share` | `auto` | nesting filters: an inner object must lie this much inside an outer one; an outer object must hold this share of inner voxels (calibrated; 0 switches them off) |
| `refinement_patch_size` | [256, 256] / [0, 160, 160] | largest window the refinement network reads around a prompt (0: the whole axis) |
| `refine_feature_cache_windows` | 32 / 1 | decoder features of this many windows are cached between prompts (speed only) |
| `skip_covered_prompts` | true / — (otherwise false) | a prompt whose object is already covered by a written mask is skipped (speed; 2D) |
| `refinement_roi_stride` | 128 / — (otherwise 0) | refinement windows on a fixed grid, so neighbouring prompts share features (speed; 2D) |
| `nms_candidate_spacing` | 0.25 / 0.12 | window of the peak search, as a share of the typical object extent measured on the training masks (the NMS itself uses each object's rays) |
| `nms_border_exclude_xy` | — / 1 (otherwise 2D 1, 3D 2) | border (grid cells) without proposals, used only when the method setting `proposal_border_<level>` is null; the method sets 0, so it has no effect in the paper's runs |
| `quality_gates_override` | — (otherwise null) | per-level quality / size gates replacing the calibrated ones (e.g. `paper/recalibrate_gates.py`) |
| `refinement_iterations` | — (otherwise 1) | refinement passes per prompt (2 needs `training.mask_prompt_fraction`) |
| `outer_from_inner_prompts` | — (otherwise true) | the outer mask of an inner prompt is an outer candidate (false is an ablation of the paper) |
| `outer_own_prompts` | — (otherwise true) | the outer level prompts objects of its own (false is an ablation: every outer object comes from an inner prompt) |
| `max_prompts_per_head` | — (otherwise `auto`) | upper bound of the prompts per window and level (KiTS23: 64) |
| `semantic_scores`, `semantic_min_nucleus`, `semantic_min_cytoplasm` | — (otherwise false, 0, 0) | mean semantic foreground of every object, and objects below the minimum removed (KiTS23 semantic gate, `paper/semantic_gate.py`) |
| `tta_flips` | — (otherwise false) | probability maps averaged over flipped tiles |

## Settings of the method (not in the templates)

`METHOD_SETTINGS` in `cytonucs_config.py` lists them with their values; the most relevant:

- **model**: 32 rays per object, U-Net depth 4 with group normalisation, refinement network of 64 filters and depth 2
  with a full-resolution head, quality head pooled over the mask, shared encoder for all levels.
- **training**: AdamW (learning rate 3e-4, decoupled weight decay 0.05 on the kernels), exponential moving average of the weights (0.999) for validation and the saved checkpoints, 3 warm-up epochs,
  decay 0.85 per `lr_decay_steps`, one epoch checkpoint kept, validation loss every 10 epochs; 25 % of the prompts
  from the model's own detections from epoch 10, and half of the detected cell prompts taken from detected nuclei.
- **loss_params**: checkpoint metric `checkpoint_w_jtpr` 0.5 (half linked JTPR, half mean AP), ray loss MAE, mask
  overlap loss Lovász, quality target per connected component.
- **augmentation**: flips (and Z flips, Z pairs of prompts in 3D), 90-degree rotations in YX, intensity 0.8-1.2, offset
  ±0.1, gamma 0.9-1.1, noise 0.01, blur 0-1 px, elastic deformation with probability 0.5, prompt centre and size
  jitter 0.1, 25 % cell prompts at the cell centre, 25 % repeated prompts on one cell.
- **inference**: proposals from probability peaks, masks assembled in order of quality with containment
  (`object_quality_containment`), mask NMS 0.5, adaptive refinement window with up to 2 expansion steps for large
  cells, 32 prompts per refinement batch.
- **evaluation**: calibration grids (`prob_thresh_range`, `nms_thresh_range`, `mask_thresh_range`).

Setting any of them in a configuration overrides it, with a notice.

## Options kept off in the paper

These keys still work but are 0 / off in every run of the paper; leave them out: `loss_weights.lambda_consistency`
and `enable_consistency`, `lambda_fragmentation`, `lambda_background_penalty`; `loss_params.w_containment_distance`,
`w_center_separation` (keep 0 if present), `center_offset_weight`; `augmentation.prompt_uniform_prob`;
`inference.center_vote_grouping`, `center_vote_radius`, `refinement_windows`, `refinement_roi_size_step`,
`residual_proposals`, `proposal_mode` other than `peaks`, `mask_assembly_*` other than `object_quality_containment`.
`inference.refinement_mode` has one value, `mask`.

## How the paper's configurations differ from the templates

`configs/README.md` lists every configuration. The final models differ from the templates in:

| Configuration | Differences from its template |
|---|---|
| `helacytonuc_e7_clean` (2D template) | `data.pool_size` 600 |
| `tissuenet_e7_b32` | `data.pool_size` 1000; fixed proposal thresholds 0.4 / 0.3; `inference.nms_candidate_spacing` 0.12; no `skip_covered_prompts` / `refinement_roi_stride` |
| `bbbc020_e7` | `training.unknown_label` 65535 (unannotated nuclei); fixed proposal thresholds 0.4 / 0.3 in the file, while the paper scores it with the settings calibrated on its validation split (`calibrate_inference.py`) |
| `p_all` (3D template) | `training.train_region_crops` true, `unknown_label` 65535, `annotated_anchor_share` 0.5; fixed proposal thresholds 0.4 / 0.3 |
| `e_zaug` | from `p_all`: `training.init_weights` = epoch 40 of the synthetic pretraining `a1_syn_pre2`, `extra_train_dirs` the synthetic volumes with `extra_train_share` 0.3, 1000 epochs, Z zoom and channel saturation |
| `kits_e8` | 1 channel, levels `mass`, `kidney`; crops of 48 x 192 x 192; `object_crop_shares` [0.4, 0.3]; Polar IoU and IoU-aware target on; `inner_min_inside_outer` 0.1; `semantic_scores` true; `max_prompts_per_head` 64; 600 epochs |
| `h3l_syn` | three levels (nucleolus, nucleus, cytoplasm); 120 epochs without weight decay and EMA; scored at its last epoch (`weights_final.weights.h5`) |
