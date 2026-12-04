"""Segment one localized hippocampal crop and save a native-grid NIfTI mask."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from experiment import build_model, normalize, pad


def run(image_file, weights, output):
    original = nib.load(image_file)
    canonical = nib.as_closest_canonical(original)
    image = canonical.get_fdata(dtype=np.float32)
    if image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 3D T1-weighted hippocampal crop.")
    protocol = json.loads(weights.with_name("protocol.json").read_text())
    padded, region = pad(normalize(image), protocol["pad_shape"])
    model = build_model().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        pred = model(torch.from_numpy(padded)[None, None]).argmax(1)[0].numpy()
    change = nib.orientations.ornt_transform(
        nib.io_orientation(canonical.affine), nib.io_orientation(original.affine))
    native = nib.orientations.apply_orientation(pred[region], change).astype(np.uint8)
    nib.save(nib.Nifti1Image(native, original.affine), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", default=Path("results/unet.pt"), type=Path)
    args = parser.parse_args()
    run(args.image, args.weights, args.output)
