"""Create an ablation of the trained interaction at model message markers only."""

import argparse
from pathlib import Path
import numpy as np


def limit(path, out):
    with np.load(path, allow_pickle=False) as w:
        if "mod_in" not in w or "header" in w:
            raise ValueError("Expected the pressure weights without header restriction")
        with out.open("xb") as stream:
            np.savez(stream, header=np.array([1], dtype=np.int32), **w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    limit(a.weights, a.out)
