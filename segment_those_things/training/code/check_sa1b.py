"""
Checks the RLE decoder on a REAL SA-1B shard, against the `area` stored in every annotation
(independent of our code): the foreground pixels of the decoded runs must equal `area`, and the
runs must cover the whole image. Also prints how many segments the images have.

    python -m segment_those_things.training.code.check_sa1b /path/sa_000020.tar --images 50
"""

import argparse
import io
import json
import tarfile

import numpy as np  # noqa: F401  (before torch: OMP error on some Anaconda setups)

from segment_those_things.training.code.core.sa1b import decode_rle_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tar")
    parser.add_argument("--images", type=int, default=50)
    args = parser.parse_args()

    checked = bad = 0
    counts = []
    with tarfile.open(args.tar) as tar:
        for member in tar:
            if not member.name.endswith(".json"):
                continue
            data = json.load(io.TextIOWrapper(tar.extractfile(member)))
            height, width = data["image"]["height"], data["image"]["width"]
            counts.append(len(data["annotations"]))
            for ann in data["annotations"]:
                runs = decode_rle_counts(ann["segmentation"]["counts"])
                checked += 1
                if runs.sum() != height * width or runs[1::2].sum() != ann["area"]:
                    bad += 1
                    if bad <= 5:
                        print(f"MISMATCH {member.name}: area {ann['area']}, decoded "
                              f"{runs[1::2].sum()}, covered {runs.sum()} of {height * width}")
            if len(counts) >= args.images:
                break
    print(f"images {len(counts)}, segments {checked}, mismatches {bad}; "
          f"segments per image: min {min(counts)} median {int(np.median(counts))} max {max(counts)}")


if __name__ == "__main__":
    main()
