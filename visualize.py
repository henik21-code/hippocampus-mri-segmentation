"""Generate held-out figures and paired group-bootstrap summaries."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from experiment import write_csv


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize(out):
    rows = read(out / "test_metrics.csv")
    summary, effects = [], []
    rng = np.random.default_rng(815)
    for label in ("1", "2"):
        grouped = {}
        for method in ("spatial_prior", "unet"):
            selected = [r for r in rows if r["label"] == label and r["method"] == method]
            groups = sorted({r["pair_proxy"] for r in selected})
            grouped[method] = np.array([
                np.mean([float(r["dice"]) for r in selected if r["pair_proxy"] == group])
                for group in groups
            ])
            distance = np.array([float(r["hd95_mm"]) for r in selected])
            summary.append(dict(label=label, method=method,
                                group_mean_dice=grouped[method].mean(),
                                crop_median_hd95_mm=np.nanmedian(distance),
                                valid_hd95=int(np.isfinite(distance).sum()),
                                empty_predictions=sum(int(r["empty_prediction"]) for r in selected),
                                crops=len(selected), groups=len(groups)))
        delta = grouped["unet"] - grouped["spatial_prior"]
        draws = rng.choice(delta, (4000, len(delta)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, (0.025, 0.975))
        effects.append(dict(label=label, mean_delta_dice=delta.mean(),
                            ci_low=low, ci_high=high, groups=len(delta)))
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_effects.csv", effects)


def plot_history(out):
    rows = read(out / "history.csv")
    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.8), layout="constrained")
    for ax, metric, name, color in zip(axes, ("train_loss", "val_dice"),
                                      ("Training Dice + CE loss", "Validation mean Dice"),
                                      ("#7244a3", "#087883")):
        ax.plot(epochs, [float(r[metric]) for r in rows], marker=".", color=color)
        ax.set(xlabel="Epoch", ylabel=name)
        ax.grid(alpha=0.22)
    best = max(rows, key=lambda row: float(row["val_dice"]))
    axes[1].axvline(int(best["epoch"]), linestyle="--", color="#647485",
                    label="Selected checkpoint")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(out / "training.png", dpi=180)
    plt.close(fig)


def gallery(out):
    labels = ("MRI", "Reference mask", "Training spatial prior", "3D U-Net")
    fig, axes = plt.subplots(3, 4, figsize=(9, 6), layout="constrained")
    colors = ("#25dbc9", "#ffc456")
    for row, tag in enumerate(("worst", "median", "best")):
        with np.load(out / f"{tag}_case.npz") as sample:
            image, truth = sample["image"], sample["truth"]
            plane = np.count_nonzero(truth, axis=(0, 1)).argmax()
            masks = [None, truth, sample["baseline"], sample["prediction"]]
            for col, ax in enumerate(axes[row]):
                ax.imshow(image[:, :, plane].T, origin="lower", cmap="gray",
                          vmin=-2, vmax=2)
                if masks[col] is not None:
                    for region, color in enumerate(colors, 1):
                        mask = masks[col][:, :, plane].T == region
                        if np.any(mask) and not np.all(mask):
                            ax.contour(mask, levels=[0.5], colors=[color], linewidths=1.2)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(labels[col])
                if col == 0:
                    case = str(sample["case"]).split(".")[0].split("_")[-1]
                    ax.set_ylabel(f"{tag.title()} · {case}\n3D Dice {float(sample['score']):.3f}",
                                  fontsize=9)
    fig.legend([Line2D([], [], color=color) for color in colors],
               ["Anterior", "Posterior"], loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(out / "overlay.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    summarize(args.out)
    plot_history(args.out)
    gallery(args.out)
