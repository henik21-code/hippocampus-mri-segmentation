"""Download and verify the Medical Segmentation Decathlon Task04 archive."""
import argparse
import hashlib
from pathlib import Path
import tarfile
import urllib.request

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar"
SHA256 = "282d808a3e84e5a52f090d9dd4c0b0057b94a6bd51ad41569aef5ff303287771"


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "Task04_Hippocampus.tar"
    if not file.exists():
        part = file.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(file)
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Archive checksum mismatch: {file}")
    with tarfile.open(file) as archive:
        archive.extractall(directory, filter="data")
    print(directory / "Task04_Hippocampus")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    main(parser.parse_args().out)
