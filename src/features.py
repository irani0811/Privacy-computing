"""Create fixed, label-independent ResNet-18 embeddings from local dataset caches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision import datasets, models

WEIGHT_FILE = "resnet18-f37072fd.pth"
SIZES = {"mnist": (60000, 10000), "cifar10": (50000, 10000), "cifar100": (50000, 10000)}


def dataset(name, root, train):
    cls = {"mnist": datasets.MNIST, "cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[name]
    return cls(str(root), train=train, download=False)


def encode(net, images, device, batch):
    x = torch.as_tensor(np.asarray(images))
    if x.ndim == 3:
        x = x.unsqueeze(-1)
    x = x.permute(0, 3, 1, 2)
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    output = []
    with torch.inference_mode():
        for pack in x.split(batch):
            raw = pack.to(device).float().div_(255)
            # No cross-image statistics or label-based transformations.
            z = torch.nn.functional.interpolate(raw, (224, 224), mode="bilinear", align_corners=False)
            z = (z - mean) / std
            h = net(z.contiguous(memory_format=torch.channels_last)).float()
            h = torch.sqrt(h.clamp_min(0))
            h = torch.nn.functional.normalize(h - h.mean(1, keepdim=True), dim=1)
            output.append(h.cpu())
    return torch.cat(output).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--datasets", choices=list(SIZES), nargs="+", default=list(SIZES))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()
    path = args.data_dir / WEIGHT_FILE
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith("f37072fd"):
        raise ValueError("unexpected torchvision ResNet-18 checkpoint")
    net = models.resnet18(weights=None)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.fc = torch.nn.Identity()
    net.eval().to(device=args.device, memory_format=torch.channels_last)
    for name in args.datasets:
        tensors = {}
        for tag, training in [("train", True), ("test", False)]:
            ds = dataset(name, args.data_dir, training)
            h = encode(net, ds.data, args.device, args.batch_size)
            expected = SIZES[name][int(not training)]
            if h.shape != (expected, 512) or not np.isfinite(h).all():
                raise ValueError("incomplete or invalid features")
            tensors["x_" + tag] = h
            tensors["y_" + tag] = np.asarray(ds.targets, dtype=np.int64)
            print(name, tag, h.shape, flush=True)
        path = args.data_dir / (name + "_resnet18.npz")
        np.savez(path, **tensors)
        meta = dict(dataset=name, encoder="ResNet18_IMAGENET1K_V1", weights_sha256=digest,
                    features_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    preprocessing="bilinear224_imagenet_sqrt_center_per_image_l2", batch=args.batch_size,
                    torch=torch.__version__, torchvision=torchvision.__version__, device=args.device,
                    hardware=torch.cuda.get_device_name() if args.device.startswith("cuda") else "CPU")
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(meta, flush=True)


if __name__ == "__main__":
    main()
