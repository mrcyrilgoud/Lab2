from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


CANONICAL_FOLDERS = ("LR_train", "HR_train", "LR_val", "HR_val")


@dataclass(frozen=True)
class PairedSample:
    basename: str
    lr_path: Path
    hr_path: Path


def require_canonical_split_dirs(data_root: str | Path) -> dict[str, Path]:
    data_root = Path(data_root)
    resolved = {name: data_root / name for name in CANONICAL_FOLDERS}
    missing = [name for name, path in resolved.items() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Canonical split folders are required before training: "
            f"{', '.join(missing)}. "
            "Expected split directories are missing from the dataset root."
        )
    return resolved


def _pngs_by_stem(folder: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        stem = path.stem
        if stem in mapping:
            raise ValueError(f"Duplicate basename '{stem}' inside {folder}")
        mapping[stem] = path
    if not mapping:
        raise ValueError(f"No PNG files found in {folder}")
    return mapping


def collect_paired_samples(lr_dir: str | Path, hr_dir: str | Path) -> list[PairedSample]:
    lr_dir = Path(lr_dir)
    hr_dir = Path(hr_dir)

    lr_files = _pngs_by_stem(lr_dir)
    hr_files = _pngs_by_stem(hr_dir)

    lr_names = set(lr_files)
    hr_names = set(hr_files)
    if lr_names != hr_names:
        only_lr = sorted(lr_names - hr_names)[:10]
        only_hr = sorted(hr_names - lr_names)[:10]
        raise ValueError(
            f"Basename mismatch between {lr_dir.name} and {hr_dir.name}. "
            f"Only in LR: {only_lr}. Only in HR: {only_hr}."
        )

    return [
        PairedSample(basename=name, lr_path=lr_files[name], hr_path=hr_files[name])
        for name in sorted(lr_names)
    ]


def load_rgb_tensor(path: str | Path, expected_size: tuple[int, int] = (256, 256)) -> Tensor:
    path = Path(path)
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != expected_size:
            raise ValueError(
                f"Expected image size {expected_size} for {path.name}, got {image.size}"
            )
        return TF.to_tensor(image)


def apply_synchronized_augmentation(
    lr_tensor: Tensor,
    hr_tensor: Tensor,
    rng: random.Random | None = None,
) -> tuple[Tensor, Tensor]:
    rng = rng or random

    if rng.random() < 0.5:
        lr_tensor = torch.flip(lr_tensor, dims=(2,))
        hr_tensor = torch.flip(hr_tensor, dims=(2,))

    if rng.random() < 0.5:
        lr_tensor = torch.flip(lr_tensor, dims=(1,))
        hr_tensor = torch.flip(hr_tensor, dims=(1,))

    rotations = rng.randrange(4)
    if rotations:
        lr_tensor = torch.rot90(lr_tensor, k=rotations, dims=(1, 2))
        hr_tensor = torch.rot90(hr_tensor, k=rotations, dims=(1, 2))

    return lr_tensor, hr_tensor


class PairedImageDataset(Dataset[tuple[Tensor, Tensor, str]]):
    def __init__(
        self,
        lr_dir: str | Path,
        hr_dir: str | Path,
        train: bool = False,
        subset_size: int | None = None,
        seed: int = 0,
    ) -> None:
        self.lr_dir = Path(lr_dir)
        self.hr_dir = Path(hr_dir)
        self.train = train
        self.samples = collect_paired_samples(self.lr_dir, self.hr_dir)

        if subset_size is not None:
            if subset_size <= 0:
                raise ValueError("subset_size must be positive when provided")
            rng = random.Random(seed)
            if subset_size < len(self.samples):
                self.samples = rng.sample(self.samples, k=subset_size)
                self.samples.sort(key=lambda sample: sample.basename)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, str]:
        sample = self.samples[index]
        lr_tensor = load_rgb_tensor(sample.lr_path)
        hr_tensor = load_rgb_tensor(sample.hr_path)

        if self.train:
            lr_tensor, hr_tensor = apply_synchronized_augmentation(lr_tensor, hr_tensor)

        return lr_tensor, hr_tensor, sample.basename
