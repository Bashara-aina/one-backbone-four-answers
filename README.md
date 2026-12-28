# One Backbone, Four Answers

Code and saved outputs for the paper *One Backbone, Four Answers: A Multi-Task Framework for Assembly Understanding* (AAIML 2027). Citation metadata is in `CITATION.cff`.

![Architecture of the shared backbone and the four task heads](results/figures/architecture.png)

The model uses one MViTv2-S backbone with a BiFPN neck for activity recognition, part detection, masks and 17-joint pose on IKEA ASM. An MViTv2-B variant is used for IndustReal.

## Main results

On the IKEA ASM test keyframes the final model reaches 65.5% activity top-1, 26.1 box AP, 9.2 mask AP and 60.3 px pose (Table II). The original heads on the same trunk reach 0.0 box AP and 248.8 px pose. Three separate models reach 58.8 box AP and 57.0 mask AP at 143.0 M parameters, and the 224 px separate models reach 35.1 and 37.4 box AP and 44.2 px pose. One shared backbone reduces the model to 61.4 M parameters, while the separate models are more accurate for boxes, masks and pose. All values in this file are rebuilt in `results/tables/`.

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

- IKEA ASM, https://ikeaasm.github.io/, dataset CC BY-NC 4.0 (code repository MIT). The expected layout under `data/ikea_asm_dataset_public/` is `ANU_ikea_dataset/indexing_files/{train_cross_env.txt,test_cross_env.txt}`, `ANU_ikea_dataset_frames/<recording>/dev{1,2,3}/images/000000.jpg`, `annotations_extracted/gt_action.npy`, `annotations_extracted/pose_annotations/<recording>/dev3/pose2d/000000.json`, and `annotations_extracted/segmentation/Final_Annotations_Segmentation_Tracking/` containing `train_manual_coco_format.json` and `test_manual_coco_format_with_part_id.json`.
- IndustReal, https://github.com/TimSchoonbeek/IndustReal, Apache-2.0. The dataset is not bundled. Place `train.csv`, `test.csv` and the recording folders under `data/industreal/`. The official step-recognition scorer comes from the same repository and is not copied here.
- Backbone initial weights (Kinetics-400 MViTv2-S and MViTv2-B through torchvision, and the IndustReal MViTv2-B checkpoint) are downloaded separately. See `NOTICE`.

Check the downloaded datasets and write the clip list with:

```bash
python3 scripts/prepare_data.py --ikea-root data/ikea_asm_dataset_public \
    --industreal-root data/industreal --out-dir data
```

## Reproduce

`python3 scripts/make_tables.py` rebuilds the CSV tables and the data for Fig. 2 on CPU without the dataset or a GPU. It compares every printed value with the paper after rounding. The script exits with status 1 because one value differs from the paper (coarsest-level held-out box AP 6.0 in the saved output against 6.1 in the paper) and two text values have no saved result file (other backbones 25.6 and 26.3, Kinetics-only 25.0 ± 0.8). Redraw Fig. 2 with `python3 results/figures/accuracy_vs_time.py`.

| Paper item | Command | Config | Checkpoint | Expected value | Time |
|---|---|---|---|---|---|
| Table I | `python3 scripts/make_tables.py` | none | none | `results/tables/table1.csv` | not recorded |
| Table II, activity, final model | `python3 scripts/evaluate.py --task activity --model joint_model --checkpoint checkpoints/joint_model_seed0.pth --out out.json` | `configs/joint_ikea_stage2.yaml` | `joint_model_seed0.pth` | 65.5% | not recorded |
| Table II, detection and masks, final model | `python3 scripts/evaluate.py --task detection_masks --model new_heads --head-kind new_det_mask --trunk-checkpoint checkpoints/joint_model_seed0.pth --head-checkpoint checkpoints/new_det_mask_seed0.pth --out out.json` | `configs/head_det_mask.yaml` | `new_det_mask_seed{0,1,2}.pth` | box AP 26.1 ± 0.4, mask AP 9.2 ± 0.1 | not recorded |
| Table II, pose, final model | `python3 scripts/evaluate.py --task pose --model new_heads --head-kind new_pose --trunk-checkpoint checkpoints/joint_model_seed0.pth --head-checkpoint checkpoints/new_pose_seed0.pth --out out.json` | `configs/head_pose.yaml` | `new_pose_seed{0,1,2}.pth` | 60.3 ± 1.2 px | not recorded |
| Table II, joint model | `python3 scripts/evaluate.py --task {activity,detection_masks,pose} --model joint_model --checkpoint checkpoints/joint_model_seed0.pth --out out.json` | `configs/joint_ikea_stage2.yaml` | `joint_model_seed0.pth` | 65.5%, 0.0 AP, 248.8 px | not recorded |
| Table II, separate 224 px | `python3 scripts/evaluate.py --task {activity,detection_masks,pose} --model {activity_only,separate_224,separate_224} --checkpoint checkpoints/{activity_only_seed0,separate_mask_rcnn_224_seed0,separate_keypoint_rcnn_224_seed0}.pth --out out.json` | `configs/activity_only_stage2.yaml`, `configs/separate_224_*.yaml` | `activity_only_seed{0,1}`, `separate_*_224_seed{0,1,2}` | 63.0, 62.3%, 35.1, 37.4 AP, 44.2 px | not recorded |
| Table II, separate full size | training and evaluation code not included | `configs/separate_full_mask_rcnn.yaml` | `separate_mask_rcnn_full_seed*` | 58.8 AP, 57.0 AP, 12.9 px | not recorded |
| Table II, constant and second run | constant: `python3 scripts/evaluate.py --task constant --constant-kind {activity,detection_masks,pose} --out out.json`; second run: the same commands with `joint_model_seed1.pth`, `new_det_mask_seed1_second_run.pth`, `new_pose_seed1_second_run.pth` | `configs/joint_ikea_stage2.yaml`, `configs/head_*.yaml` | seed 0 for constant, second-run checkpoints for the second run | 64.5%, 25.9 AP, 9.1 AP, 51.1 px | not recorded |
| Table II, parameters | `python3 scripts/measure_cost.py --what params --system {original,final,separate_224,separate_full}` | none | none | 57.5 M, 61.4 M, 143.0 M | not recorded |
| Table II, memory, network and end to end | timing harness not included | none | none | `results/tables/table2.csv` | not recorded |
| Table III, original head trained alone | pose: `python3 scripts/evaluate.py --task pose --model original_pose_head_alone --trunk-checkpoint checkpoints/joint_model_seed0.pth --head-checkpoint checkpoints/original_pose_head_alone_seed0.pth --population heldout`; box: `python3 scripts/evaluate.py --task detection_masks --model new_heads --head-kind dense_detection --trunk-checkpoint checkpoints/joint_model_seed0.pth --head-checkpoint checkpoints/dense_detection_seed0.pth --population heldout` | `configs/head_pose_hrnet_coarsest.yaml`, `configs/head_dense_detection.yaml` | `original_pose_head_alone_seed*`, `dense_detection_seed*` | pose 68.2 ± 0.8 px; box 1.3, 1.7 | not recorded |
| Table III, wrong pose labels | training: `python3 scripts/train_head.py --head wrong_pose_labels --config configs/head_wrong_pose_labels.yaml --features data/features --seed 0 --out runs/head`; no stored checkpoint | `configs/head_wrong_pose_labels.yaml` | not included | 194.0 ± 2.1 px | not recorded |
| Table III, new head all levels | the Table II new-head commands with `--population heldout` or `--population test` | `configs/head_det_mask.yaml`, `configs/head_pose.yaml` | `new_det_mask_seed*`, `new_pose_seed*` | 42.7 AP held-out, 26.1 AP test, 27.3 px held-out, 60.3 px test | not recorded |
| Table III, coarsest level only | the new-head commands with `--head-kind coarsest_det_mask` and `--head-kind coarsest_pose` | `configs/head_det_mask_coarsest.yaml`, `configs/head_pose_coarsest.yaml` | `coarsest_det_mask_seed*`, `coarsest_pose_seed*` | 6.6, 6.1 AP held-out, 1.7 AP test, 64.7 px | not recorded |
| Table III, behind the neck | pose: `--task pose --model new_heads --head-kind neck_pose`; detection: `--task detection_masks --model new_heads --head-kind neck_det_mask` | `configs/head_neck_det_mask.yaml`, `configs/head_pose.yaml` | `neck_pose_seed*`, `neck_det_mask_seed0.pth` | 371 px pose, 0.0 box AP | not recorded |
| Table III, constant | `python3 scripts/evaluate.py --task constant --constant-kind pose --population heldout` | none | none | 162.4 px held-out, 171.5 px test, 0.0 AP test | not recorded |
| Table IV, IndustReal | evaluation code and detection loss not included; training entry point `python3 scripts/train_joint.py --dataset industreal --config configs/joint_industreal_seed0.yaml` | `configs/joint_industreal_seed0.yaml`, `configs/joint_industreal_seed2.yaml` | `industreal_model_seed0.pth`, `industreal_model_seed2.pth` | `results/tables/table4.csv` | not recorded |
| Text diagnosis numbers | diagnostic scripts not included; values in `results/raw/` | none | none | `results/raw/` | not recorded |
| Fig. 2 | `python3 scripts/make_tables.py` and `python3 results/figures/accuracy_vs_time.py` | none | none | `results/figures/accuracy_vs_time.pdf` | none |

## Checkpoints

The weight files are not stored in this repository. `checkpoints/MANIFEST.csv` records the model name, seed, parameter count, licence, source SHA-256 and table row for every file. File, size, licence and SHA-256 are repeated here.

| File | Size (MB) | Licence | SHA-256 |
|---|---:|---|---|
| `joint_model_seed0.pth` | 230.1 | CC BY-NC 4.0 | `32ab3301f6afc419cb85d2d4a35ae1be78da497ba92bd78f3b6bfb06fe61659c` |
| `joint_model_seed1.pth` | 230.1 | CC BY-NC 4.0 | `bd201b982ac5b2c2029782f54a1523006626a3562bc371839d766fc5f7ab423b` |
| `industreal_model_seed0.pth` | 314.2 | Apache-2.0 | `9b6036b15a3d55880f2309e9078dd5666383a508d5c9dc182f1c323c293a3f6b` |
| `industreal_model_seed2.pth` | 314.2 | Apache-2.0 | `19d1483962b9b91368375647682c3a5aea689eeacb0f3e3b549c7f44eefd696d` |
| `new_det_mask_seed0.pth` | 79.6 | CC BY-NC 4.0 | `fa9347dc59d1bcfccc70de710a665040468eb27598edbf06d918160fed8c7c12` |
| `new_det_mask_seed1.pth` | 79.6 | CC BY-NC 4.0 | `103f0d11dc8dbe9a9389c7f089b7968abd320eddafe0bd399ba72e0733df5667` |
| `new_det_mask_seed2.pth` | 79.6 | CC BY-NC 4.0 | `6e5a3fa3cc1e8fcce84480c93489477e84d7c19ca5cdb19894ee17c336b2100e` |
| `new_pose_seed0.pth` | 14.4 | CC BY-NC 4.0 | `9cc6bbff29020a63cf216bac628bcfc50743e07769351db69e591c5f08207ed5` |
| `new_pose_seed1.pth` | 14.4 | CC BY-NC 4.0 | `460f20ff1585075206ddc5b0ecb988fcc89088297e2117c9fe68bd8601ae1a08` |
| `new_pose_seed2.pth` | 14.4 | CC BY-NC 4.0 | `d01b3c461482165cac83a770fc79442508dfcfd23f2c30e10c2886fd5f7ff66d` |
| `new_det_mask_seed1_second_run.pth` | 79.6 | CC BY-NC 4.0 | `ed626bd474ad6b0c617a50fe04379814b807c216773f0e9b36840858d85d6a63` |
| `new_pose_seed1_second_run.pth` | 14.4 | CC BY-NC 4.0 | `eb7d4e40c36efd418a9cf67752dae8e3592a4c6010101ddc541d90ce3de2d6da` |
| `coarsest_pose_seed0.pth` | 4.2 | CC BY-NC 4.0 | `9d1a794c0be54ceeb602f5557e8e6120432612a03d3e1a8633566376bb8c3ef8` |
| `coarsest_pose_seed1.pth` | 4.2 | CC BY-NC 4.0 | `2b7b04526964068c0522d514aecc59226f68f499fae1f9c6b6832d0228000bca` |
| `coarsest_pose_seed2.pth` | 4.2 | CC BY-NC 4.0 | `2232fc0d48a473c9529a5b7ff7ae76885cc7901e848ec3022af446a3be5b7588` |
| `coarsest_det_mask_seed0.pth` | 79.6 | CC BY-NC 4.0 | `08ad58da4fbb7131d265f7a9eafa902ebb4d778d9a3c8b67e095b826c41b832d` |
| `coarsest_det_mask_seed1.pth` | 79.6 | CC BY-NC 4.0 | `21593f061482b5b56263093fb452b09edf52433a5168c649eb59b9544bf94983` |
| `dense_detection_seed0.pth` | 18.7 | CC BY-NC 4.0 | `798787678774d214223c2914cba42bedfa34cb4820286a1cf1ef3842c3e96b4f` |
| `dense_detection_seed1.pth` | 18.7 | CC BY-NC 4.0 | `5f1d6a13a49d6768b4664e92117e2823ef31b6d76bb58f418d2f7be2e266b023` |
| `original_pose_head_alone_seed0.pth` | 2.2 | CC BY-NC 4.0 | `572b9b860a6335533aeea4f3be40862d70c2c3aa84b8f0afb064ee0697789385` |
| `original_pose_head_alone_seed1.pth` | 2.2 | CC BY-NC 4.0 | `a2c2079beb840891dd1d8f9a020cb42986fecd476b62039b0b7a91f28815079f` |
| `original_pose_head_alone_seed2.pth` | 2.2 | CC BY-NC 4.0 | `a1367efa4991b508aba068d5dae796aa13dca69685bc13dac59aa831b34a1d51` |
| `neck_det_mask_seed0.pth` | 68.6 | CC BY-NC 4.0 | `1f161a224083c0eb6e95be4541ff3c93c244b0586aa52301e9bfb868ecd261ca` |
| `neck_pose_seed0.pth` | 3.4 | CC BY-NC 4.0 | `4ff8c93b78a207cd88114908cb5252d17229500eef5bb564abc7d2463751d1cc` |
| `neck_pose_seed1.pth` | 3.4 | CC BY-NC 4.0 | `837e22cc32b529ea080dc96c087bdf1cf4e4ae159a599b1ac7b88c6ac4a64222` |
| `neck_pose_seed2.pth` | 3.4 | CC BY-NC 4.0 | `2daffd2cd3154901d38f62a68588a2338e1054fff2030448cdb59f6305ff8407` |
| `activity_only_seed0.pth` | 230.1 | CC BY-NC 4.0 | `94b830703af82b3324f17af63dcb6fc84e380f354b2ccf350528e43a7a02b72d` |
| `activity_only_seed1.pth` | 230.1 | CC BY-NC 4.0 | `3fe2e11ed294a4a43b0b01e939b4840ee69d240a4e0696c8b71f68ef3aecc1e0` |
| `separate_mask_rcnn_224_seed0.pth` | 184.1 | CC BY-NC 4.0 | `7aed558a6d395ab6683e69d1fac67c79d53147c6177e848077c73eaba3b3ca31` |
| `separate_mask_rcnn_224_seed2.pth` | 184.1 | CC BY-NC 4.0 | `8b9bb0601806cf9675dfb5ad35bd89195c5655eae42c15de118ad1a2e7333cc3` |
| `separate_keypoint_rcnn_224_seed0.pth` | 237.1 | CC BY-NC 4.0 | `7829488433a94bc23241daa8aa22857ec6a567160708e379ca21103335eede54` |
| `separate_keypoint_rcnn_224_seed1.pth` | 237.1 | CC BY-NC 4.0 | `93e7fd60aed57ea47c32e846ad289d59ce6523a05786b5ec9b530e1ea555fcd9` |
| `separate_keypoint_rcnn_224_seed2.pth` | 237.1 | CC BY-NC 4.0 | `5da57a63d598b3386535a004e0abf6cd5fdc43b9250083936ba8bc99f4840c84` |
| `separate_mask_rcnn_full_seed0.pth` | 184.1 | CC BY-NC 4.0 | `801053f1e805364099bf12d091bee5b933fe183f1cf5976b79c7dd0ac588a6fb` |
| `separate_mask_rcnn_full_seed123.pth` | 184.1 | CC BY-NC 4.0 | `ea48f370d48bb8907c1a3d3f9c6070f185888c1b9a03885741212cb3b8fd6dc6` |
| `separate_mask_rcnn_full_seed456.pth` | 184.1 | CC BY-NC 4.0 | `9d391d1809c6eacdc25ebab60ef2a830551bc28733095911daad241c6ef70861` |

## Known issues in the original training

The original joint training keeps the errors reported in the paper. Activity clip labels are the mean of the per-frame class numbers rounded down (`src/assembly_mtl/losses/ikea_losses.py`, `act_loss`, also in `training/ikea_joint.py`). Clips without a detection box count as background targets for every anchor (`training/ikea_joint.py`, `det_loss`). The pose fallback path in `data/ikea_dataset.py` divides the height by 1920 instead of 1080, which scales 84.5% of the training pose height labels by 0.5625. The new pose heads and all reported scores use the correct pose scale. Neck (BiFPN) outputs reach about 1e9 to 1e12 in magnitude (`results/raw/neck_magnitudes.json`), and the original heads consume them without normalisation.

## Limitations

The IndustReal seed 1 run was stopped at 30% by a rule set in advance and is not included. The IndustReal training entry point stops at the detection loss because the YOLOv8-style detection loss is not included. The IndustReal evaluation, full-size separate-model training and evaluation, dense-head training, separate-model training, diagnostic scripts and timing harness are also not included. The held-out recordings are held out from head training only; the frozen backbone was trained on recordings that include them. Some checks were run once. Test sets were read once and were not re-run for this repository.

## Licence and citation

The code is released under the Apache License 2.0 (`LICENSE`). Model weights are licensed according to the datasets they were trained on: CC BY-NC 4.0 for IKEA ASM, as required by the IKEA ASM dataset licence; Apache-2.0 for IndustReal, matching the IndustReal repository. Third-party code, data and weight sources are listed in `NOTICE`. The IndustReal YOLOv8-style head is an independent implementation of an anchor-free distributional head design; Ultralytics YOLOv8 is AGPL-3.0 and no Ultralytics code is bundled. Citation metadata is in `CITATION.cff`; author list and DOI will be added after publication.
