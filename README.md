# One Backbone, Four Answers

Code and saved results for the paper *One Backbone, Four Answers: A Multi-Task Framework for Assembly Understanding* (AAIML 2027). Citation details are in `CITATION.cff`.

![Architecture of the shared backbone and the four task heads](results/figures/architecture.png)

The original model is one MViTv2-S backbone with a BiFPN neck and four task heads (activity, part detection, masks and 17-joint pose). The final IKEA ASM model does not use the neck: its new detection/mask and pose heads read the backbone taps directly. On the IKEA ASM test keyframes it reaches 65.5% activity top-1, 26.1 box AP, 20.4 mask AP and 60.3 px pose (Table II). The original heads on the same trunk reach 0.0 box AP and 248.8 px pose.

Three separate models (Mask R-CNN and Keypoint R-CNN) reach 58.8 box AP, 57.0 mask AP and 12.9 px pose at 143.0 M parameters, and their 224 px versions reach 35.1 and 37.4 box AP and 44.2 px. A single shared backbone lowers the cost to 61.4 M parameters and 326 ms end to end (FP32, against 365 and 511 ms for the separate systems). The separate systems are more accurate for boxes, masks and pose. The table values are rebuilt from the files in `results/raw/` by `scripts/make_tables.py`.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest -q
```

Python 3.13 with CUDA 13.0 produced the reported numbers. `requirements.txt` pins the package versions.

## Data

The repository contains no dataset frames, labels, feature caches or third-party weights.

- IKEA ASM, https://ikeaasm.github.io/, CC BY-NC 4.0. The expected layout under `data/ikea_asm_dataset_public/` is `ANU_ikea_dataset/indexing_files/{train_cross_env.txt,test_cross_env.txt}`, `ANU_ikea_dataset_frames/<recording>/dev{1,2,3}/images/000000.jpg`, `annotations_extracted/gt_action.npy`, `annotations_extracted/pose_annotations/<recording>/dev3/pose2d/000000.json`, and `annotations_extracted/segmentation/Final_Annotations_Segmentation_Tracking/` with `train_manual_coco_format.json` and `test_manual_coco_format_with_part_id.json`.
- IndustReal, https://github.com/TimSchoonbeek/IndustReal, Apache-2.0. Its results are in Table IV; place `train.csv`, `test.csv` and the recording folders under `data/industreal/`.
- Backbone initial weights (Kinetics-400 MViTv2-S through torchvision) are downloaded separately. See `NOTICE`.

Check the downloaded datasets and write the clip list with:

```bash
python3 scripts/prepare_data.py --ikea-root data/ikea_asm_dataset_public \
    --industreal-root data/industreal --out-dir data
```

## Reproduce

`python3 scripts/make_tables.py` rebuilds the CSV tables and the data for the accuracy figure on CPU without the dataset or a GPU. It compares every printed value with the paper after rounding and exits with status 0 when all match. `python3 results/figures/accuracy_vs_time.py` redraws `results/figures/accuracy_vs_time.pdf`; the paper's Fig. 2 is drawn from `results/figures/gap.tex` with the same table values. `results/raw/paper_extras.json` holds the remaining paper numbers not carried by the other raw files (Table III joint-training row and two cells, Table I IndustReal steps, the intervals, the held-out oracle AP, the pose-label shares, the frame counts, the stage-2 starting learning rate and the three timing sessions); `scripts/make_tables.py` reads and checks them. `results/tables/table1_training.csv` lists the training settings of Table I.

The main commands are listed below. `python3 scripts/evaluate.py --help`, `scripts/train_head.py --help` and `scripts/train_joint.py --help` give the remaining options.

- Activity, final model: `python3 scripts/evaluate.py --task activity --model joint_model --checkpoint checkpoints/joint_model_seed0.pth --out out.json`
- Detection and masks, final model: `python3 scripts/evaluate.py --task detection_masks --model new_heads --head-kind new_det_mask --trunk-checkpoint checkpoints/joint_model_seed0.pth --head-checkpoint checkpoints/new_det_mask_seed0.pth --out out.json`
- Pose, final model: `python3 scripts/evaluate.py --task pose --model new_heads --head-kind new_pose --trunk-checkpoint checkpoints/joint_model_seed0.pth --head-checkpoint checkpoints/new_pose_seed0.pth --out out.json`
- Head ablations use `--population heldout` with the same commands; `--head-kind coarsest_det_mask`, `--head-kind coarsest_pose`, `--head-kind neck_det_mask` and `--head-kind neck_pose` select the other rows of Table III.
- Constant baselines: `python3 scripts/evaluate.py --task constant --constant-kind pose --population heldout` (also `activity` and `detection_masks`).
- Head training on frozen features: `python3 scripts/train_head.py --head det_mask --seed 0 --features data/features --out runs/head` (`scripts/extract_features.py` writes the feature cache).
- Joint training: `python3 scripts/train_joint.py --config configs/joint_ikea_stage1.yaml`; parameters: `python3 scripts/measure_cost.py --system final`.
- IndustReal joint training: `python3 scripts/train_joint.py --dataset industreal --out runs/industreal_joint` (the options are in `src/assembly_mtl/training/industreal_joint.py`; the model is `src/assembly_mtl/models/industreal_model.py`).

The part-mask AP in Table II uses the corrected mask rule (`mask > 0.5` on the probabilities) and is read from `results/raw/check_masks_test.json`: run 1 seeds 0-2 reach 20.4 ± 0.3 and run 2 reaches 20.0. The earlier 9.2 and 9.1 values came from a second sigmoid on the probabilities and are replaced. The held-out mask AP of the new head under the same rule is 31.0 ± 0.4, and the separate 224 px models reach 35.1 and 35.2.

## Checkpoints

The weight files are not stored in git. `checkpoints/MANIFEST.csv` lists every file with its seed, size, parameter count, licence, SHA-256 and the table row it belongs to. The files are attached to the v1.0.0 release, and `python3 scripts/download_checkpoints.py joint_model_seed0.pth` downloads one of them and checks its SHA-256.

## Known issues in the original training

The original code path keeps the errors reported in the paper:

1. The activity label of a training clip is the mean of the per-frame class numbers, rounded down; this is wrong for 10.7% of the top-view clips (`src/assembly_mtl/losses/ikea_losses.py`, `act_loss_ce`).
2. 67% of the training clips have no labelled box and count as background at every anchor (`src/assembly_mtl/losses/ikea_losses.py`, `det_loss_pos_anchors`).
3. In 84.5% of the clips the height of the pose label is scaled by 0.5625, because the fallback path divides it by 1920 instead of 1080 (`src/assembly_mtl/data/ikea_dataset.py`, `IkeaMtlDataset._load_pose`).
4. The original segmentation head was trained on activity labels, so it gives no part masks (`src/assembly_mtl/losses/ikea_losses.py`, `seg_loss_dense`; `src/assembly_mtl/models/ikea_mtl_model.py`, `SegHeadIkea`).
5. The original box loss writes the box target into the first of the 16 anchor slots only and averages the error over all cells, almost all of them without a part (`src/assembly_mtl/losses/ikea_losses.py`, `det_loss_pos_anchors`).
6. The first box evaluation did not fit this loss (`src/assembly_mtl/evaluation.py`, `evaluate_detection_joint`). With a decoder that fits, AP is still 0.0 on the training clips.
7. A reshape between the stages of the original detection head reshapes the previous box output as `view(B, 4, 16, H, W)` before averaging the anchor slots (`src/assembly_mtl/models/cascade_head.py`, `IkeaCascadeDetHead.forward`); one batch normalization serves all four feature levels (`cascade_head.py`, `_StageHead`).
8. The neck has no normalization layers, and its values reach 1e9 to 1e12 on IKEA ASM (`src/assembly_mtl/models/ikea_mtl_model.py`, `LightweightFPN`; `results/raw/neck_magnitudes.json`).
9. The separate 224 px image models normalize the images twice, once in `src/assembly_mtl/evaluation.py` (`_frame_tensor_224`) and again inside the torchvision transform; this costs the Mask R-CNN about 2 to 3 mask AP on held-out recordings.
10. The IndustReal step head has a training loss near zero but an F1 of 0.21 and 0.24 on its own training recordings. The reason is unknown (`results/raw/industreal_results.json`).

The new heads and all reported scores use the correct pose scale, the correct mask rule and standard losses.

## Not included

The IndustReal model code is included under the AGPL-3.0 licence (see `NOTICE` and `LICENSE-AGPL-3.0.txt`); its weights are attached to the v1.0.0 release. Its results, split lists and settings are kept, and the IndustReal seed 1 run was stopped at 30% by a rule set in advance. Also not included: training code for the separate 224 px and full-size models, evaluation of the full-size separate models, dense-head training, the diagnostic scripts and the timing harness (their results are in `results/raw/`). The held-out recordings are held out from head training only, because the frozen backbone was trained on recordings that include them. Some checks were run once, and the test sets were read once.

## Licence and citation

The code is released under the Apache License 2.0 (`LICENSE`), except the IndustReal model and training files listed in `NOTICE`, which are released under AGPL-3.0 (`LICENSE-AGPL-3.0.txt`). Weights trained on IKEA ASM are licensed CC BY-NC 4.0, as required by the IKEA ASM dataset licence; weights trained on IndustReal are Apache-2.0. Third-party sources are listed in `NOTICE`. Citation metadata is in `CITATION.cff`; the author list and DOI will be added after publication.
