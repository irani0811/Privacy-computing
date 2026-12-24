"""Validate local archives and construct torchvision's offline data layout."""
import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np
from torchvision.datasets import CIFAR10, CIFAR100, MNIST
from torchvision.datasets.utils import check_integrity, extract_archive

WEIGHT_HASH = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def prepare(root, npz):
    weights = root / "resnet18-f37072fd.pth"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHT_HASH:
        raise ValueError("unexpected torchvision checkpoint")
    raw = root / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if npz:
        with np.load(npz, allow_pickle=False) as f:
            for prefix, split, n in [("train", "train", 60000), ("t10k", "test", 10000)]:
                x, y = f["x_" + split], f["y_" + split]
                if x.dtype != np.uint8 or y.dtype != np.uint8 or x.shape != (n, 28, 28) or y.shape != (n,):
                    raise ValueError("unexpected MNIST images or labels")
                for suffix, content in [("images-idx3-ubyte", struct.pack(">IIII", 2051, n, 28, 28) + x.tobytes()),
                                        ("labels-idx1-ubyte", struct.pack(">II", 2049, n) + y.tobytes())]:
                    path = raw / (prefix + "-" + suffix)
                    if path.exists() and path.read_bytes() != content:
                        raise ValueError(f"refusing to overwrite different data: {path}")
                    if not path.exists():
                        path.write_bytes(content)
    for file, md5 in MNIST.resources:
        gz = raw / file
        if not gz.with_suffix("").exists():
            if not check_integrity(str(gz), md5):
                raise ValueError(f"missing or invalid {gz}")
            extract_archive(str(gz), str(raw))
    for cls in (CIFAR10, CIFAR100):
        if not (root / cls.base_folder).exists():
            archive = root / cls.filename
            if not check_integrity(str(archive), cls.tgz_md5):
                raise ValueError(f"missing or invalid {archive}")
            extract_archive(str(archive), str(root))
    for cls, n in [(MNIST, 60000), (CIFAR10, 50000), (CIFAR100, 50000)]:
        for train, count in [(True, n), (False, 10000)]:
            if len(cls(str(root), train=train, download=False)) != count:
                raise ValueError(f"unexpected {cls.__name__} count")
        print(cls.__name__, n, 10000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--mnist-npz", type=Path, help="optional Keras-style local MNIST file")
    args = parser.parse_args()
    prepare(args.data_dir, args.mnist_npz)
