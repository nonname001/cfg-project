"""Pack a method's shards into one file in ADM's format (arr_0: (N, 256, 256, 3) uint8), for ADM's own evaluator.py.

usage: python pack_npz.py runs/fid/cfg_w4 --n 10000      -> runs/fid/cfg_w4/samples_10000.npz
Only needed for the cross-check against ADM's TensorFlow evaluator; fid_eval.py reads the shards directly.
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np

from common import CLASSES


def pack(folder, n):
    """Stream shards into one npz, so N images never sit in memory at once."""
    target = folder / f"samples_{n}.npz"
    tmp = target.with_name(target.stem + ".tmp.npz")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        with zf.open("arr_0.npy", "w", force_zip64=True) as f:
            np.lib.format.write_array_header_1_0(f, dict(descr="|u1", fortran_order=False, shape=(n, 256, 256, 3)))
            for j in range(n // CLASSES):
                f.write(np.ascontiguousarray(np.load(folder / f"shard_{j:02d}.npz")["arr_0"]).tobytes())
        with zf.open("labels.npy", "w") as f:
            np.save(f, np.arange(n) % CLASSES)
    tmp.replace(target)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--n", type=int, required=True)
    a = p.parse_args()
    print(pack(Path(a.folder), a.n))
