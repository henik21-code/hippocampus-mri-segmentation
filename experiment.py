"""Train and evaluate a MONAI 3D U-Net on cropped hippocampal MRI."""

import argparse
import csv
import json
from pathlib import Path
import platform

import monai
import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
from torch.utils.data import DataLoader, TensorDataset

SEED = 481
CLASSES = (1, 2)


def split_cases(metadata):
    # Group consecutive release IDs (1,2), (3,4), etc. as bilateral proxies.
    cases = sorted(Path(record["image"]).name for record in metadata["training"])
    groups = {}
    for case in cases:
        numeric = int(case.split("_")[1].split(".")[0])
        groups.setdefault((numeric - 1) // 2, []).append(case)
    ordered = np.random.default_rng(SEED).permutation(sorted(groups))
    a, b = round(0.7 * len(ordered)), round(0.85 * len(ordered))
    return {name: [(case, int(group)) for group in subset for case in groups[group]]
            for name, subset in zip(("train", "val", "test"), np.split(ordered, (a, b)))}


def load_case(root, case):
    img = nib.as_closest_canonical(nib.load(root / "imagesTr" / case))
    seg = nib.as_closest_canonical(nib.load(root / "labelsTr" / case))
    if img.shape != seg.shape or not np.allclose(img.affine, seg.affine, atol=1e-4):
        raise ValueError(f"Image and label geometry mismatch in {case}")
    image = img.get_fdata(dtype=np.float32)
    label = np.asarray(seg.dataobj)
    if not np.isfinite(image).all() or not set(np.unique(label)).issubset({0, 1, 2}):
        raise ValueError(f"Invalid volume in {case}")
    return normalize(image), label.astype(np.uint8), img.header.get_zooms()[:3]


def normalize(image):
    lo, hi = np.percentile(image, (1, 99))
    image = np.clip(image, lo, hi)
    image = (image - image.mean()) / max(image.std(), 1e-6)
    return image.astype(np.float32)


def pad(array, shape):
    start = [(size - length)//2 for size, length in zip(shape, array.shape)]
    if any(s < 0 for s in start):
        raise ValueError(f"Volume {array.shape} exceeds padded shape {shape}.")
    region = tuple(slice(s, s+n) for s, n in zip(start, array.shape))
    output = np.zeros(shape, dtype=array.dtype)
    output[region] = array
    return output, region


def dice(pred, truth):
    size = int(pred.sum()) + int(truth.sum())
    return 2 * np.count_nonzero(pred & truth) / size if size else np.nan


def hd95(pred, truth, spacing):
    if not pred.any() or not truth.any():
        return np.nan
    pred_edge = pred ^ ndimage.binary_erosion(pred)
    truth_edge = truth ^ ndimage.binary_erosion(truth)
    pred_to_truth = ndimage.distance_transform_edt(~truth_edge, sampling=spacing)[pred_edge]
    truth_to_pred = ndimage.distance_transform_edt(~pred_edge, sampling=spacing)[truth_edge]
    return max(np.percentile(pred_to_truth, 95), np.percentile(truth_to_pred, 95))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_model():
    return monai.networks.nets.UNet(spatial_dims=3, in_channels=1, out_channels=3,
                                   channels=(8, 16, 24), strides=(2, 2), num_res_units=1)


def run(root, output, epochs, threads):
    monai.utils.set_determinism(seed=SEED)
    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((root / "dataset.json").read_text())
    splits = split_cases(metadata)
    write_csv(output / "split.csv", [
        dict(case=case, pair_proxy=group, split=split)
        for split, cases in splits.items() for case, group in cases
    ])
    volumes = {case: load_case(root, case) for cases in splits.values() for case, _ in cases}
    shape = tuple(4 * int(np.ceil(max(volumes[k][0].shape[a]
                                      for k, _ in splits["train"]) / 4))
                  for a in range(3))
    x, y, regions = {}, {}, {}
    for case, (image, label, _) in volumes.items():
        x[case], regions[case] = pad(image, shape)
        y[case], _ = pad(label, shape)

    def dataloader(split, shuffle=False):
        keys = [case for case, _ in splits[split]]
        images = torch.from_numpy(np.stack([x[k] for k in keys]))[:, None]
        labels = torch.from_numpy(np.stack([y[k] for k in keys]))[:, None]
        return DataLoader(TensorDataset(images, labels), batch_size=6, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(SEED))

    train, val, test = dataloader("train", True), dataloader("val"), dataloader("test")
    model = build_model()
    loss_fn = monai.losses.DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    history, best = [], -1
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for image, label in train:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(image), label.long())
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.inference_mode():
            scores = [dice(pred == c, truth == c)
                      for image, label in val
                      for pred, truth in zip(model(image).argmax(1).numpy(), label[:, 0].numpy())
                      for c in CLASSES]
        score = float(np.nanmean(scores))
        history.append(dict(epoch=epoch, train_loss=np.mean(losses), val_dice=score))
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), output / "unet.pt")
        print(f"Epoch {epoch:02d} | loss {np.mean(losses):.4f} | validation Dice {score:.4f}",
              flush=True)
    write_csv(output / "history.csv", history)

    train_masks = np.stack([y[case] for case, _ in splits["train"]])
    prior = np.stack([(train_masks == c).sum(axis=0) for c in (0, *CLASSES)]).argmax(axis=0)
    model.load_state_dict(torch.load(output / "unet.pt", weights_only=True))
    model.eval()
    with torch.inference_mode():
        predictions = np.concatenate([model(image).argmax(1).numpy() for image, _ in test])
    rows, ranked = [], []
    for (case, group), padded_prediction in zip(splits["test"], predictions):
        image, truth, spacing = volumes[case]
        scores = []
        for name, padded in (("spatial_prior", prior), ("unet", padded_prediction)):
            pred = padded[regions[case]]
            for c in CLASSES:
                overlap = dice(pred == c, truth == c)
                if name == "unet":
                    scores.append(overlap)
                rows.append(dict(case=case, pair_proxy=group, method=name, label=c,
                                 dice=overlap, hd95_mm=hd95(pred == c, truth == c, spacing),
                                 empty_prediction=int(not np.any(pred == c))))
        ranked.append((float(np.nanmean(scores)), case, image, truth,
                       padded_prediction[regions[case]], prior[regions[case]]))
    write_csv(output / "test_metrics.csv", rows)
    ranked.sort(key=lambda item: (item[0], item[1]))
    for tag, index in (("worst", 0), ("median", len(ranked)//2), ("best", -1)):
        score, case, image, truth, pred, baseline = ranked[index]
        np.savez_compressed(output / f"{tag}_case.npz", score=score, case=case, image=image,
                            truth=truth, prediction=pred, baseline=baseline)
    (output / "protocol.json").write_text(json.dumps(dict(
        seed=SEED, best_epoch=best_epoch, epochs=epochs, threads=threads, pad_shape=shape,
        labels=metadata["labels"], python=platform.python_version(), torch=torch.__version__,
        monai=monai.__version__, counts={k: len(v) for k,v in splits.items()},
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Extracted Task04_Hippocampus")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    run(args.data, args.out, args.epochs, args.threads)
