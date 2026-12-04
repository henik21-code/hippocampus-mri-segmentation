# Hippocampus Segmentation in T1-Weighted Brain MRI

This project compares a compact **MONAI 3D U-Net** with a training-only spatial prior on cropped T1-weighted MRI. The task is to delineate the **anterior and posterior hippocampus** inside a localized 3D crop. The spatial prior provides a reference for how much segmentation accuracy can be obtained from crop positioning alone.

![Held-out MRI crops with reference, spatial prior and 3D U-Net contours](results/overlay.png)

The three examples are ranked by 3D test Dice: lowest, median, and highest. Each row shows the same axial slice across columns, selected by maximum reference foreground area for visualization. The labels in the figure give 3D scores across the complete crops.

## Held-out results

Higher Dice is better. Lower HD95 is better.

| Hippocampal region | Spatial prior Dice | 3D U-Net Dice | Spatial prior HD95 (mm) | 3D U-Net HD95 (mm) |
|---|---:|---:|---:|---:|
| Anterior | 0.699 | **0.860** | 3.00 | **1.41** |
| Posterior | 0.636 | **0.845** | 3.16 | **1.73** |

The paired Dice improvement was **+0.161** anteriorly (95% bootstrap interval +0.127 to +0.198) and **+0.208** posteriorly (+0.167 to +0.252). HD95 was defined for every crop and class. Validation selected epoch **13**.

**Failure analysis.** Crop 358 had the lowest mean U-Net Dice (0.784), with HD95 above 3.5 mm for both labels. In the illustrated slice, part of the predicted posterior contour extends into the reference anterior region, and a small anterior reference island is missed. Crop 370 (Dice 0.845) also shows a displaced anterior–posterior boundary despite reasonable outer coverage. Crop 001 reached mean Dice 0.898. These examples show why regional overlap and boundary errors both matter. The spatial prior sets a meaningful baseline because the data are centered on the target anatomy.

## Data and split

**Medical Segmentation Decathlon, Task04 Hippocampus.** The pipeline reads the 260 publicly labeled NIfTI crops from Vanderbilt University Medical Center and creates its own train, validation and held-out splits. The separate official challenge test images have no public labels and were excluded.

| Split | Crops | Proxy groups |
|---|---:|---:|
| Training | 183 | 119 |
| Validation | 38 | 25 |
| Held-out evaluation | 39 | 26 |

The release has separate left and right crops without explicit subject IDs. Consecutive odd–even release IDs were held together as inferred bilateral pairs, based on the observed numbering structure and [the documented pairing analysis](https://fidopt.io/dataset/L2R_HippocampusMR_Seg/). Some pairs have only one labeled crop. The split and bootstrap use these IDs as proxies; subject identity remains unverified. The full assignment is in [split.csv](results/split.csv).

## Model and evaluation

1. **Preprocess.** Canonicalize image and label orientation and verify affine alignment. Clip each image to its own 1st and 99th intensity percentiles, standardize its intensity, and center-pad both arrays to a 44 × 60 × 48 grid. The grid comes from training crop shapes rounded up to multiples of four. Native voxel spacing is preserved. Predictions are scored only on the unpadded extent.
2. **Train.** Use a MONAI U-Net with channels 8/16/24 and two stride-2 levels. The model predicts background, anterior and posterior voxels. Train with batch size 6, AdamW (learning rate 0.002) and combined Dice and cross-entropy loss. Background is excluded from the Dice term. Choose the checkpoint with the highest mean foreground crop-class Dice on validation over 20 epochs.
3. **Compare.** The intensity-independent baseline assigns each voxel the majority class among training masks centered on the same grid. Evaluate the prior and the chosen U-Net on the same held-out crops.
4. **Measure.** Calculate Dice for each class and take the mean across proxy groups after averaging bilateral crops within each group. Calculate HD95 in millimetres as the larger of the two directed 95th-percentile surface distances using NIfTI voxel spacing. Summarize HD95 by crop median and report how many crops have a defined distance. An empty prediction against a positive reference gets Dice zero; its HD95 is undefined. Estimate paired Dice differences with 4,000 proxy-group bootstrap draws. The intervals condition on this split and fitted model.

![Training loss and validation Dice by epoch](results/training.png)

## Run locally

Use Python 3.12. Run the commands from this repository's root in PowerShell, Terminal or Git Bash. Install the CPU PyTorch build first and use a virtual environment if you already have another PyTorch installation.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python fetch_data.py
python experiment.py --data data/Task04_Hippocampus --out reproduced
python visualize.py --out reproduced
```

The dataset download is about 28 MB and is verified against the archive SHA-256. The pretrained checkpoint and its protocol file are included in `results/`. To run inference with those weights, substitute a localized T1 MRI crop from `imagesTr` for `CROP.nii.gz`.

```bash
python infer.py CROP.nii.gz predicted_mask.nii.gz
```

The resulting NIfTI stores labels 0, 1, and 2 on the input crop’s original voxel grid. This inference path assumes an already localized crop that fits the training grid.

## Outputs and scope

- [Training history](results/history.csv), [run configuration](results/protocol.json), and [3D U-Net weights](results/unet.pt)
- [Crop-level test metrics](results/test_metrics.csv), [summary](results/summary.csv), and [paired effects](results/paired_effects.csv)
- A single public dataset, one fixed split, one training seed, and a simple spatial baseline. External performance and whole-brain localization require separate evaluation. The evaluation describes agreement with dataset annotations on these crops.

**Data attribution.** Medical Segmentation Decathlon Task04 Hippocampus, Vanderbilt University Medical Center, distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The derived MRI overlay and included visualization arrays retain that license. Changes include orientation canonicalization, intensity normalization, slicing, and overlay rendering. Download source: [Task04 archive](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar). Background reading: [Antonelli et al., The Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9).
