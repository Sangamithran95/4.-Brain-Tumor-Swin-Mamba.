"""Localized and Globalized Frequency Fusion Swin-Mamba (SSM-inspired) model
for brain tumor classification from MRI: the complete project in one file.

The sequence block is a custom SSM-inspired PyTorch module, NOT the official Mamba library.

Place this file in the project root, next to dataset/Training and dataset/Testing.
Python 3.10-3.12. Packages: torch torchvision numpy Pillow scikit-learn scipy matplotlib

    python Brain_Tumor_Complete.py setup --archive path/to/archive.zip
    python Brain_Tumor_Complete.py check

Train (batch 16, identical test images removed from Training, separate output folder):
    python Brain_Tumor_Complete.py train --model resnet18  --batch-size 16 --exclude-test-duplicates --output-dir clean_run
    python Brain_Tumor_Complete.py train --model swin_tiny --batch-size 16 --exclude-test-duplicates --output-dir clean_run
    python Brain_Tumor_Complete.py train --model proposed  --batch-size 16 --exclude-test-duplicates --output-dir clean_run

Evaluate checkpoints and draw all graphs (curves, confusion matrices, saliency, comparison):
    python Brain_Tumor_Complete.py evaluate --model all --batch-size 16 --output-dir clean_run

Train then evaluate everything:
    python Brain_Tumor_Complete.py all --batch-size 16 --exclude-test-duplicates --output-dir clean_run

The default batch size is 32 (as in the original config.py). Running train in a folder that
already has checkpoints resumes them; --fresh backs them up and restarts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, Swin_T_Weights, resnet18, swin_t


# ============================================================================
# from config.py
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
MODEL_NAMES = ("resnet18", "swin_tiny", "proposed")
DISPLAY_NAMES = {
    "resnet18": "ResNet18",
    "swin_tiny": "Swin Transformer Tiny",
    "proposed": "Proposed (Swin + Local/Global FFT + SSM-inspired)",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Read-only record of the earlier 5-epoch experiment. No code writes to this file.
HISTORICAL_FILE = PROJECT_ROOT / "historical_results.json"


@dataclass
class Config:
    # Paths
    data_dir: Path = PROJECT_ROOT / "dataset"
    output_dir: Path = PROJECT_ROOT  # holds checkpoints/, results/, figures/

    # Training
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    early_stopping: bool = True
    patience: int = 12
    min_delta: float = 0.0
    scheduler_factor: float = 0.5
    scheduler_patience: int = 4  # must stay below `patience`, or the LR never drops in time
    amp: bool = True             # mixed precision, used on CUDA only
    num_workers: int = 2
    device: str = "auto"         # auto | cuda | cpu

    # Data
    image_size: int = 224
    val_fraction: float = 0.2
    split_seed: int = 42         # fixes the 80:20 split
    seed: int = 42               # weight init, shuffling, augmentation
    exclude_test_duplicates: bool = False
    limit_per_class: int = 0     # 0 = use everything (non-zero is for smoke tests only)

    # Model
    pretrained: bool = True
    dropout: float = 0.2
    ssm_state_expand: int = 1
    fft_shift: bool = False

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).expanduser().resolve()
        self.output_dir = Path(self.output_dir).expanduser().resolve()

    def run_name(self, model_name: str) -> str:
        return f"{model_name}_seed{self.seed}"

    def checkpoint_dir(self, model_name: str) -> Path:
        return self.output_dir / "checkpoints" / self.run_name(model_name)

    def result_dir(self, model_name: str) -> Path:
        return self.output_dir / "results" / self.run_name(model_name)

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "figures"

    def to_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


# ============================================================================
# from utils/checkpoint.py
# ============================================================================
def save_checkpoint(state: dict, path: Path) -> None:
    """Write to a temporary file first, so an interruption cannot corrupt a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    except (OSError, RuntimeError) as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not save {path}. Check free disk space: allow about "
                           "1.5 GB for the checkpoints of all three models.") from exc


def load_checkpoint(path: Path) -> dict:
    """Load a checkpoint written by this project. Never open untrusted files with this."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Could not read checkpoint {path}; it may be damaged.") from exc


def save_history(history: list[dict], result_dir: Path) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    tmp = result_dir / "history.json.tmp"
    tmp.write_text(json.dumps(history, indent=2))
    os.replace(tmp, result_dir / "history.json")
    with open(result_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def get_rng_state(loader_generator: torch.Generator) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader": loader_generator.get_state(),
    }


def set_rng_state(state: dict, loader_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    loader_generator.set_state(state["loader"])


# ============================================================================
# from utils/metrics.py
# ============================================================================
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(CLASS_NAMES)))
    correct, total = int((y_true == y_pred).sum()), len(y_true)
    ci = binomtest(correct, total).proportion_ci(method="wilson")
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_95ci": [float(ci.low), float(ci.high)],
        "correct": correct,
        "total": total,
    }
    for average in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=average, zero_division=0)
        out.update({f"precision_{average}": float(p), f"recall_{average}": float(r),
                    f"f1_{average}": float(f)})
    out["report"] = classification_report(y_true, y_pred, labels=labels,
                                          target_names=list(CLASS_NAMES), digits=4,
                                          zero_division=0)
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar test on the images where exactly one of two models is right."""
    a_only = int(((pred_a == y_true) & (pred_b != y_true)).sum())
    b_only = int(((pred_b == y_true) & (pred_a != y_true)).sum())
    n = a_only + b_only
    p = float(binomtest(a_only, n, 0.5).pvalue) if n else 1.0
    return {"only_a_correct": a_only, "only_b_correct": b_only, "p_value": p}


# ============================================================================
# from utils/visualization.py
# ============================================================================
def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(history: list[dict], max_epochs: int, title: str, path: Path) -> None:
    """Accuracy and loss curves. The x-axis spans the full epoch budget."""
    epochs = [h["epoch"] for h in history]
    best = min(history, key=lambda h: h["val_loss"])["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, label in zip(axes, ("acc", "loss"), ("Accuracy", "Loss")):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], label="Training", marker=".")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], label="Validation", marker=".")
        ax.axvline(best, color="gray", linestyle="--", label=f"Best val loss (epoch {best})")
        if epochs[-1] < max_epochs:
            ax.axvline(epochs[-1], color="red", linestyle=":", label=f"Stopped at {epochs[-1]}")
        ax.set(xlabel="Epoch", ylabel=label, xlim=(1, max(max_epochs, 2)))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    _save(fig, path)


def plot_confusion_matrix(matrix: list[list[int]], title: str, path: Path) -> None:
    cm = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(xticks=range(4), yticks=range(4), xlabel="Predicted", ylabel="True", title=title)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    _save(fig, path)


def plot_comparison(names: list[str], old: list[float | None], new: list[float | None],
                    path: Path) -> None:
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, values, label in ((-0.2, old, "Previous (5 epochs)"),
                                  (0.2, new, "New (up to 100 epochs)")):
        bars = ax.bar(x + offset, [np.nan if v is None else v for v in values], 0.4, label=label)
        ax.bar_label(bars, labels=["" if v is None else f"{v:.2f}" for v in values], fontsize=8)
    ax.set(xticks=x, ylabel="Test accuracy (%)", ylim=(0, 112),
           title="Test accuracy: previous vs new experiment")
    ax.set_xticklabels(names)
    ax.legend(loc="upper center", ncol=2)
    _save(fig, path)


def save_saliency(model: torch.nn.Module, samples: list, transform, device: torch.device,
                  path: Path) -> None:
    """Vanilla gradient saliency |d(predicted logit) / d(input)|. This is not Grad-CAM."""
    from PIL import Image

    model.eval()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    fig, axes = plt.subplots(len(samples), 3, figsize=(10, 3.3 * len(samples)), squeeze=False)
    for row, (file, label) in zip(axes, samples):
        with Image.open(file) as im:
            x = transform(im.convert("RGB"))
        inp = x.unsqueeze(0).to(device).requires_grad_(True)
        logits = model(inp)
        pred = int(logits.argmax(1))
        grad, = torch.autograd.grad(logits[0, pred], inp)
        sal = grad[0].abs().amax(0).cpu()
        sal = (sal / sal.quantile(0.99).clamp(min=1e-12)).clamp(0, 1)
        image = (x * std + mean).clamp(0, 1).permute(1, 2, 0)
        prob = float(torch.softmax(logits, 1)[0, pred])
        row[0].imshow(image)
        row[0].set_title(f"True: {CLASS_NAMES[label]}")
        row[1].imshow(sal, cmap="inferno")
        row[1].set_title("Gradient saliency")
        row[2].imshow(image)
        row[2].imshow(sal, cmap="inferno", alpha=0.45)
        row[2].set_title(f"Predicted: {CLASS_NAMES[pred]} ({prob:.3f})")
        for ax in row:
            ax.axis("off")
    fig.suptitle("Gradient-based input importance (not Grad-CAM)")
    _save(fig, path)


# ============================================================================
# from utils/dataset.py
# ============================================================================
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
Sample = tuple[Path, int]


def scan_folder(root: Path) -> list[Sample]:
    """Return sorted (path, label) pairs from root/<class_name>/ folders."""
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}\nSee 'Dataset setup' in README.md.")
    samples: list[Sample] = []
    for label, name in enumerate(CLASS_NAMES):
        folder = root / name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)
        if not files:
            raise RuntimeError(f"No images in {folder}")
        samples.extend((p, label) for p in files)
    return samples


def pixel_hash(path: Path) -> str:
    """Hash of decoded grayscale pixels, so re-encoded copies still match."""
    try:
        with Image.open(path) as im:
            gray = im.convert("L")
            return hashlib.md5(str(gray.size).encode() + gray.tobytes()).hexdigest()
    except Exception as exc:
        raise RuntimeError(f"Unreadable image: {path}") from exc


def hash_files(paths: list[Path]) -> list[str]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(pixel_hash, paths))


def test_overlap(train: list[Sample], test: list[Sample]) -> set[str]:
    """Relative names ('class/file') of test images whose pixels also occur in Training."""
    train_hashes = set(hash_files([p for p, _ in train]))
    hashes = hash_files([p for p, _ in test])
    return {f"{p.parent.name}/{p.name}" for (p, _), h in zip(test, hashes) if h in train_hashes}


def make_split(cfg: Config) -> tuple[list[Sample], list[Sample]]:
    """Stratified 80:20 split of Training/, saved to disk and shared by all models.

    Identical images stay on the same side, so validation never contains a copy of a
    training image. Testing/ is only read here if exclude_test_duplicates is set.
    """
    root = cfg.data_dir / "Training"
    samples = scan_folder(root)
    suffix = "_no_test_dups" if cfg.exclude_test_duplicates else ""
    if cfg.limit_per_class:
        suffix += f"_limit{cfg.limit_per_class}"
    split_file = cfg.output_dir / "results" / f"split_seed{cfg.split_seed}{suffix}.json"
    present = {f"{p.parent.name}/{p.name}": (p, y) for p, y in samples}

    if split_file.exists():
        saved = json.loads(split_file.read_text())
        if sorted(present) != saved["source_files"]:
            raise RuntimeError(f"Training/ has changed since {split_file} was made. "
                               "Delete that file (and old checkpoints) to start a new experiment.")
        return [present[n] for n in saved["train"]], [present[n] for n in saved["val"]]

    print("Creating the train/validation split (hashing images once)...")
    hashes = hash_files([p for p, _ in samples])
    excluded: set[str] = set()
    if cfg.exclude_test_duplicates:
        excluded = set(hash_files([p for p, _ in scan_folder(cfg.data_dir / "Testing")]))

    train_names: list[str] = []
    val_names: list[str] = []
    n_excluded = 0
    rng = random.Random(cfg.split_seed)
    for label in range(len(CLASS_NAMES)):
        groups: dict[str, list[str]] = defaultdict(list)
        for (path, y), digest in zip(samples, hashes):
            if y != label:
                continue
            if digest in excluded:
                n_excluded += 1
                continue
            groups[digest].append(f"{path.parent.name}/{path.name}")
        ordered = list(groups.values())
        rng.shuffle(ordered)
        if cfg.limit_per_class:
            ordered = ordered[: cfg.limit_per_class]
        target = round(cfg.val_fraction * sum(len(g) for g in ordered))
        in_val = 0
        for group in ordered:
            if in_val + len(group) <= target:
                val_names.extend(group)
                in_val += len(group)
            else:
                train_names.extend(group)

    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps({
        "split_seed": cfg.split_seed, "val_fraction": cfg.val_fraction,
        "excluded_test_duplicates": n_excluded, "source_files": sorted(present),
        "train": train_names, "val": val_names,
    }, indent=1))
    return [present[n] for n in train_names], [present[n] for n in val_names]


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    steps: list = [transforms.Resize((image_size, image_size), antialias=True)]
    if train:  # augmentation is applied to training images only
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class MRIDataset(Dataset):
    def __init__(self, samples: list[Sample], transform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        try:
            with Image.open(path) as im:
                image = im.convert("RGB")  # handles the L, RGBA and P files in this dataset
        except Exception as exc:
            raise RuntimeError(f"Unreadable image: {path}") from exc
        return self.transform(image), label


def seed_worker(_: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(samples: list[Sample], cfg: Config, train: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        MRIDataset(samples, build_transforms(cfg.image_size, train)),
        batch_size=cfg.batch_size, shuffle=train, num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker, generator=generator,
    )


# ============================================================================
# from models/swin_backbone.py
# ============================================================================
def load_swin_tiny(pretrained: bool = True) -> nn.Module:
    try:
        return swin_t(weights=Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
    except Exception as exc:
        raise RuntimeError(
            "Could not load pretrained Swin-T weights. Check the internet connection "
            "(the first run downloads them)."
        ) from exc


class SwinBackbone(nn.Module):
    """(B, 3, 224, 224) -> (B, 49, 768): the final 7x7 token grid."""

    out_dim = 768

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        model = load_swin_tiny(pretrained)
        self.features = model.features
        self.norm = model.norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.features(x))  # (B, 7, 7, 768)
        return x.flatten(1, 2)           # (B, 49, 768)


# ============================================================================
# from models/baselines.py
# ============================================================================
def build_resnet18(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    try:
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    except Exception as exc:
        raise RuntimeError("Could not load pretrained ResNet18 weights. Check the internet "
                           "connection (the first run downloads them).") from exc
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_swin_tiny(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    model = load_swin_tiny(pretrained)
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model


# ============================================================================
# from models/local_fft.py
# ============================================================================
class LocalFFTBranch(nn.Module):
    """(B, 1, 224, 224) grayscale -> (B, 128).

    224x224 gives 7x7 = 49 non-overlapping patches. Their log-magnitude spectra
    are averaged, pooled to 8x8 (64 values) and projected 64 -> 128.
    """

    def __init__(self, patch_size: int = 32, pool_size: int = 8, out_dim: int = 128,
                 fft_shift: bool = False) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.pool_size = pool_size
        self.fft_shift = fft_shift
        self.proj = nn.Linear(pool_size * pool_size, out_dim)

    def spectrum(self, gray: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        if gray.ndim != 4 or gray.shape[1] != 1:
            raise ValueError(f"Expected (B, 1, H, W), got {tuple(gray.shape)}")
        if gray.shape[-2] % p or gray.shape[-1] % p:
            raise ValueError(f"Image size must be divisible by the patch size {p}")
        patches = gray.float().squeeze(1).unfold(1, p, p).unfold(2, p, p)  # (B,7,7,32,32)
        magnitude = torch.log1p(torch.abs(torch.fft.fft2(patches)))
        if self.fft_shift:
            magnitude = torch.fft.fftshift(magnitude, dim=(-2, -1))
        return magnitude.mean(dim=(1, 2))  # aggregate over patches: (B, 32, 32)

    def forward(self, gray: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(self.spectrum(gray).unsqueeze(1), self.pool_size)
        return self.proj(pooled.flatten(1))  # (B, 64) -> (B, 128)


# ============================================================================
# from models/global_fft.py
# ============================================================================
class GlobalFFTBranch(nn.Module):
    """(B, 1, H, W) grayscale -> log magnitude -> 16x16 (256 values) -> (B, 128)."""

    def __init__(self, pool_size: int = 16, out_dim: int = 128, fft_shift: bool = False) -> None:
        super().__init__()
        self.pool_size = pool_size
        self.fft_shift = fft_shift
        self.proj = nn.Linear(pool_size * pool_size, out_dim)

    def forward(self, gray: torch.Tensor) -> torch.Tensor:
        if gray.ndim != 4 or gray.shape[1] != 1:
            raise ValueError(f"Expected (B, 1, H, W), got {tuple(gray.shape)}")
        magnitude = torch.log1p(torch.abs(torch.fft.fft2(gray.float())))
        if self.fft_shift:
            magnitude = torch.fft.fftshift(magnitude, dim=(-2, -1))
        pooled = F.adaptive_avg_pool2d(magnitude, self.pool_size)
        return self.proj(pooled.flatten(1))  # (B, 256) -> (B, 128)


# ============================================================================
# from models/frequency_fusion.py
# ============================================================================
class FrequencyFusion(nn.Module):
    """[128 local | 128 global] -> 256 (Linear, ReLU, Dropout) -> 768."""

    def __init__(self, branch_dim: int = 128, hidden_dim: int = 256,
                 out_dim: int = 768, dropout: float = 0.2) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(2 * branch_dim, hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout)
        )
        self.to_token_dim = nn.Linear(hidden_dim, out_dim)

    def forward(self, local: torch.Tensor, global_: torch.Tensor) -> torch.Tensor:
        return self.to_token_dim(self.fuse(torch.cat([local, global_], dim=1)))


# ============================================================================
# from models/ssm_block.py
# ============================================================================
class LightweightSSMBlock(nn.Module):
    """(B, L, D) -> (B, L, D), residual.

        h_t = a * h_{t-1} + (1 - a) * u_t,   a = sigmoid(theta)
        y_t = c * h_t + d * u_t
    """

    def __init__(self, dim: int = 768, expand: int = 1, kernel_size: int = 3,
                 dropout: float = 0.0) -> None:
        super().__init__()
        inner = dim * expand
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * inner)
        self.conv = nn.Conv1d(inner, inner, kernel_size, padding=kernel_size // 2, groups=inner)
        # Decay values start spread between about 0.27 and 0.95
        self.theta = nn.Parameter(torch.linspace(-1.0, 3.0, inner))
        self.c = nn.Parameter(torch.ones(inner))
        self.d = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, dim)
        self.dropout = nn.Dropout(dropout)

    def scan(self, u: torch.Tensor) -> torch.Tensor:
        a = torch.sigmoid(self.theta).to(u.dtype)
        state = torch.zeros_like(u[:, 0])
        states = []
        for t in range(u.shape[1]):  # L = 49, so an explicit loop is cheap
            state = a * state + (1.0 - a) * u[:, t]
            states.append(state)
        return torch.stack(states, dim=1) * self.c + u * self.d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        u = F.silu(self.conv(u.transpose(1, 2)).transpose(1, 2))
        y = self.scan(u) * F.silu(gate)
        return x + self.dropout(self.out_proj(y))


# ============================================================================
# from models/proposed_model.py
# ============================================================================
class ProposedModel(nn.Module):
    """Input: ImageNet-normalised (B, 3, 224, 224). Output: (B, 4) logits."""

    def __init__(self, num_classes: int = 4, pretrained: bool = True, dropout: float = 0.2,
                 ssm_state_expand: int = 1, fft_shift: bool = False) -> None:
        super().__init__()
        self.backbone = SwinBackbone(pretrained)
        self.local_branch = LocalFFTBranch(fft_shift=fft_shift)
        self.global_branch = GlobalFFTBranch(fft_shift=fft_shift)
        self.fusion = FrequencyFusion(dropout=dropout)
        self.ssm = LightweightSSMBlock(dim=self.backbone.out_dim, expand=ssm_state_expand)
        self.norm = nn.LayerNorm(self.backbone.out_dim)
        self.classifier = nn.Linear(self.backbone.out_dim, num_classes)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("luma", torch.tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1),
                             persistent=False)

    def to_grayscale(self, x: torch.Tensor) -> torch.Tensor:
        """Undo ImageNet normalisation, then take luminance in [0, 1].

        The FFT branches must see the real image intensities, not normalised channels.
        """
        rgb = (x * self.std + self.mean).clamp(0.0, 1.0)
        return (rgb * self.luma).sum(dim=1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone(x)                                        # (B, 49, 768)
        gray = self.to_grayscale(x)                                      # (B, 1, 224, 224)
        freq = self.fusion(self.local_branch(gray), self.global_branch(gray))  # (B, 768)
        tokens = tokens + freq.unsqueeze(1)                              # broadcast to 49 tokens
        tokens = self.ssm(tokens)                                        # (B, 49, 768)
        return self.classifier(self.norm(tokens.mean(dim=1)))            # (B, 4)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Inference helper. Training uses raw logits with CrossEntropyLoss."""
        self.eval()
        return torch.softmax(self(x), dim=1)


# ============================================================================
# from models/__init__.py
# ============================================================================
def build_model(name: str, num_classes: int = 4, pretrained: bool = True,
                dropout: float = 0.2, ssm_state_expand: int = 1,
                fft_shift: bool = False) -> nn.Module:
    if name == "resnet18":
        return build_resnet18(num_classes, pretrained)
    if name == "swin_tiny":
        return build_swin_tiny(num_classes, pretrained)
    if name == "proposed":
        return ProposedModel(num_classes, pretrained, dropout, ssm_state_expand, fft_shift)
    raise ValueError(f"Unknown model '{name}'. Choose resnet18, swin_tiny or proposed.")


# ============================================================================
# from training/engine.py
# ============================================================================
# Settings that must not change between an interrupted run and its continuation
RESUME_KEYS = ("batch_size", "learning_rate", "weight_decay", "scheduler_factor",
               "scheduler_patience", "val_fraction", "split_seed", "seed", "dropout",
               "ssm_state_expand", "fft_shift", "exclude_test_duplicates", "limit_per_class",
               "pretrained", "image_size")


def add_config_args(parser: argparse.ArgumentParser) -> None:
    d = Config()
    parser.add_argument("--data-dir", type=Path, default=d.data_dir)
    parser.add_argument("--output-dir", type=Path, default=d.output_dir)
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--lr", type=float, default=d.learning_rate, dest="learning_rate")
    parser.add_argument("--weight-decay", type=float, default=d.weight_decay)
    parser.add_argument("--patience", type=int, default=d.patience)
    parser.add_argument("--no-early-stopping", action="store_false", dest="early_stopping",
                        help="always run every epoch")
    parser.add_argument("--num-workers", type=int, default=d.num_workers)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=d.device)
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--seed", type=int, default=d.seed,
                        help="training seed; the data split stays fixed at seed 42")
    parser.add_argument("--exclude-test-duplicates", action="store_true",
                        help="drop Training images that also appear in Testing")
    parser.add_argument("--limit-per-class", type=int, default=0, help="smoke tests only")
    parser.add_argument("--no-pretrained", action="store_false", dest="pretrained")


def config_from_args(args: argparse.Namespace) -> Config:
    fields = Config.__dataclass_fields__
    cfg = Config(**{k: v for k, v in vars(args).items() if k in fields})
    if cfg.epochs < 1 or cfg.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be at least 1")
    return cfg


def get_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Install the CUDA build "
                           "of PyTorch (see README) or use --device cpu.")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_epoch(model, loader, criterion, device, amp, optimizer=None, scaler=None):
    """One pass over the loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                if not torch.isfinite(loss):
                    raise RuntimeError("Loss became NaN/Inf. Try --no-amp.")
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, correct / seen


def train_model(name: str, cfg: Config, fresh: bool = False) -> None:
    device = get_device(cfg.device)
    ckpt_dir, result_dir = cfg.checkpoint_dir(name), cfg.result_dir(name)
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"

    if fresh:  # keep the old run instead of deleting it
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for folder in (ckpt_dir, result_dir):
            if folder.exists():
                shutil.move(str(folder), f"{folder}_backup_{stamp}")

    resume = load_checkpoint(last_path) if last_path.exists() else None
    if resume:
        current = cfg.to_dict()
        changed = [k for k in RESUME_KEYS if resume["config"][k] != current[k]]
        if changed:
            raise RuntimeError(f"Cannot resume {name}: settings changed ({', '.join(changed)}). "
                               "Use the original values, or --fresh to start again.")

    set_seed(cfg.seed)
    train_samples, val_samples = make_split(cfg)
    train_loader = make_loader(train_samples, cfg, train=True)
    val_loader = make_loader(val_samples, cfg, train=False)

    # On resume the weights come from the checkpoint, so nothing needs downloading
    model = build_model(name, pretrained=cfg.pretrained and resume is None, dropout=cfg.dropout,
                        ssm_state_expand=cfg.ssm_state_expand, fft_shift=cfg.fft_shift).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience)
    amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start, best_loss, bad_epochs, history = 1, float("inf"), 0, []
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        if amp and resume["scaler"]:
            scaler.load_state_dict(resume["scaler"])
        set_rng_state(resume["rng"], train_loader.generator)
        start, best_loss = resume["epoch"] + 1, resume["best_val_loss"]
        bad_epochs, history = resume["bad_epochs"], resume["history"]
        print(f"Resuming {name} after epoch {resume['epoch']}")

    print(f"\n=== {DISPLAY_NAMES[name]} | device={device} | train={len(train_samples)} "
          f"val={len(val_samples)} ===")

    for epoch in range(start, cfg.epochs + 1):
        if cfg.early_stopping and bad_epochs >= cfg.patience:
            break
        began = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, amp,
                                          optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, amp)
        scheduler.step(val_loss)

        improved = val_loss < best_loss - cfg.min_delta
        best_loss = val_loss if improved else best_loss
        bad_epochs = 0 if improved else bad_epochs + 1
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "lr": lr,
                        "seconds": round(time.time() - began, 1)})

        if improved:
            save_checkpoint({"model_name": name, "model": model.state_dict(), "epoch": epoch,
                             "val_loss": val_loss, "val_acc": val_acc,
                             "config": cfg.to_dict()}, best_path)
        save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "epoch": epoch, "best_val_loss": best_loss, "bad_epochs": bad_epochs,
                         "history": history, "rng": get_rng_state(train_loader.generator),
                         "config": cfg.to_dict()}, last_path)
        save_history(history, result_dir)

        print(f"Epoch {epoch:3d}/{cfg.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} "
              f"| val loss {val_loss:.4f} acc {val_acc:.4f} | lr {lr:.2e} "
              f"| {history[-1]['seconds']}s{'  * best' if improved else ''}", flush=True)

    if cfg.early_stopping and bad_epochs >= cfg.patience:
        print(f"Early stopping: no validation-loss improvement for {cfg.patience} epochs.")
    if history:
        plot_history(history, cfg.epochs, DISPLAY_NAMES[name],
                     cfg.figure_dir / f"{cfg.run_name(name)}_curves.png")


def training_cli(name: str) -> None:
    parser = argparse.ArgumentParser(description=f"Train {DISPLAY_NAMES[name]}")
    add_config_args(parser)
    parser.add_argument("--fresh", action="store_true", help="back up the old run and restart")
    args = parser.parse_args()
    try:
        train_model(name, config_from_args(args), args.fresh)
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to resume from the last full epoch.")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}")


# ============================================================================
# from training/evaluate.py
# ============================================================================
@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for images, y in loader:
        probs.append(torch.softmax(model(images.to(device)), dim=1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def evaluate_one(name: str, cfg: Config, samples, overlap: set[str], device, saliency: int):
    ckpt = load_checkpoint(cfg.checkpoint_dir(name) / "best.pt")
    saved = ckpt["config"]
    model = build_model(name, pretrained=False, dropout=saved["dropout"],
                        ssm_state_expand=saved["ssm_state_expand"],
                        fft_shift=saved["fft_shift"])
    model.load_state_dict(ckpt["model"])
    model.to(device)

    probs, y_true = predict(model, make_loader(samples, cfg, train=False), device)
    y_pred = probs.argmax(1)
    metrics = compute_metrics(y_true, y_pred)

    keep = np.array([f"{p.parent.name}/{p.name}" not in overlap for p, _ in samples])
    clean = compute_metrics(y_true[keep], y_pred[keep]) if keep.any() else None

    out = cfg.result_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    history_file = out / "history.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else []
    info = {
        "model": name, "best_epoch": ckpt["epoch"], "epochs_run": len(history),
        "epoch_budget": saved["epochs"], "val_loss": ckpt["val_loss"],
        "val_acc": ckpt["val_acc"], "trained_without_test_duplicates":
        saved["exclude_test_duplicates"], "pretrained": saved["pretrained"],
        "smoke_test": bool(saved["limit_per_class"]),
        "test": metrics, "test_without_train_duplicates": clean,
    }
    (out / "test_metrics.json").write_text(json.dumps(info, indent=2))
    (out / "classification_report.txt").write_text(metrics["report"])
    np.savetxt(out / "confusion_matrix.csv", np.array(metrics["confusion_matrix"]), fmt="%d",
               delimiter=",", header=",".join(CLASS_NAMES), comments="")
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true", "predicted", "also_in_training",
                         *[f"p_{c}" for c in CLASS_NAMES]])
        for (path, _), t, p, pr, k in zip(samples, y_true, y_pred, probs, keep):
            writer.writerow([f"{path.parent.name}/{path.name}", CLASS_NAMES[t], CLASS_NAMES[p],
                             int(not k), *[f"{v:.6f}" for v in pr]])

    run = cfg.run_name(name)
    plot_confusion_matrix(metrics["confusion_matrix"], DISPLAY_NAMES[name],
                          cfg.figure_dir / f"{run}_confusion_matrix.png")
    if history:
        plot_history(history, saved["epochs"], DISPLAY_NAMES[name],
                     cfg.figure_dir / f"{run}_curves.png")
    if saliency:
        chosen = []
        for label in range(len(CLASS_NAMES)):
            chosen += [s for s in samples if s[1] == label][:saliency]
        save_saliency(model, chosen, build_transforms(cfg.image_size, False), device,
                      cfg.figure_dir / f"{run}_saliency.png")

    print(f"\n=== {DISPLAY_NAMES[name]} (best epoch {ckpt['epoch']}) ===")
    print(f"Test accuracy: {100 * metrics['accuracy']:.4f}% "
          f"({metrics['correct']}/{metrics['total']})")
    if clean and overlap:
        print(f"Without the {len(overlap)} test images also in Training: "
              f"{100 * clean['accuracy']:.4f}% ({clean['correct']}/{clean['total']})")
    print(metrics["report"])
    return info, y_true, y_pred


def write_comparison(cfg: Config, results: dict, predictions: dict) -> None:
    historical = {}
    if HISTORICAL_FILE.exists():
        historical = json.loads(HISTORICAL_FILE.read_text())["test_accuracy_percent"]

    def pct(value) -> str:
        return "not run" if value is None else f"{value:.4f}"

    lines = [f"# Previous vs new experiment (seed {cfg.seed})", ""]
    if any(r["smoke_test"] or not r["pretrained"] for r in results.values()):
        lines += ["**NOT A VALID EXPERIMENT: at least one model was a smoke test or was "
                  "trained without pretrained weights.**", ""]
    lines += [
             "| Model | Previous test acc. % (5 ep.) | New test acc. % | Change (points) "
             "| New precision | New recall | New F1 | Epochs run / best "
             "| New acc. % without duplicated test images |",
             "|---|---|---|---|---|---|---|---|---|"]
    names, old_values, new_values = [], [], []
    for name in MODEL_NAMES:
        old = historical.get(name)
        info = results.get(name)
        test = info["test"] if info else None
        new = 100 * test["accuracy"] if test else None
        clean = info["test_without_train_duplicates"] if info else None
        cells = [
            DISPLAY_NAMES[name],
            "not recorded" if old is None else f"{old:.4f}",
            pct(new),
            "n/a" if old is None or new is None else f"{new - old:+.4f}",
            *([f"{test[k]:.4f}" for k in ("precision_macro", "recall_macro", "f1_macro")]
              if test else ["not run"] * 3),
            f"{info['epochs_run']} / {info['best_epoch']}" if info else "not run",
            pct(100 * clean["accuracy"] if clean else None),
        ]
        lines.append("| " + " | ".join(cells) + " |")
        names.append("Proposed" if name == "proposed" else DISPLAY_NAMES[name])
        old_values.append(old)
        new_values.append(new)

    lines += ["", "Precision, recall and F1 are macro averages. The previous experiment's "
              "precision, recall, F1, losses and validation metrics were not supplied, so they "
              "are not reported.", "",
              "The two experiments differ in epochs, scheduler, early stopping and possibly "
              "augmentation and split, so a change cannot be attributed to epochs alone."]

    if "proposed" in predictions:
        y_true, ours = predictions["proposed"]
        lines += ["", "## Paired significance (exact McNemar, proposed vs baseline)", ""]
        for name in ("resnet18", "swin_tiny"):
            if name not in predictions:
                continue
            r = mcnemar_exact(y_true, ours, predictions[name][1])
            verdict = ("a difference at the 0.05 level" if r["p_value"] < 0.05
                       else "no significant difference")
            lines.append(f"- vs {DISPLAY_NAMES[name]}: only proposed correct "
                         f"{r['only_a_correct']}, only baseline correct {r['only_b_correct']}, "
                         f"p = {r['p_value']:.4g} ({verdict}).")

    out = cfg.output_dir / "results" / f"comparison_seed{cfg.seed}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    plot_comparison(names, old_values, new_values,
                    cfg.figure_dir / f"comparison_seed{cfg.seed}.png")
    print("\n" + "\n".join(lines))
    print(f"\nSaved: {out}")


def evaluate_models(cfg: Config, models: list[str], saliency: int = 1) -> None:
    device = get_device(cfg.device)
    test = scan_folder(cfg.data_dir / "Testing")
    if cfg.limit_per_class:  # smoke test only
        test = [s for label in range(4) for s in
                [t for t in test if t[1] == label][:cfg.limit_per_class]]
    print("Checking Testing/ against Training/ for identical images...")
    overlap = test_overlap(scan_folder(cfg.data_dir / "Training"), test)

    results, predictions = {}, {}
    for name in MODEL_NAMES:  # load every finished model so the table stays complete
        if not (cfg.checkpoint_dir(name) / "best.pt").exists():
            if name in models:
                print(f"Skipping {name}: no checkpoint yet. Train it first.")
            continue
        info, y_true, y_pred = evaluate_one(name, cfg, test, overlap, device,
                                            saliency if name in models else 0)
        results[name], predictions[name] = info, (y_true, y_pred)
    if not results:
        raise RuntimeError("No trained checkpoints found.")
    write_comparison(cfg, results, predictions)


def evaluate_cli() -> None:
    parser = argparse.ArgumentParser(description="Evaluate on the Testing folder")
    add_config_args(parser)
    parser.add_argument("--model", choices=(*MODEL_NAMES, "all"), default="all")
    parser.add_argument("--saliency", type=int, default=1, help="saliency images per class")
    args = parser.parse_args()
    try:
        models = list(MODEL_NAMES) if args.model == "all" else [args.model]
        evaluate_models(config_from_args(args), models, args.saliency)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}")


# ============================================================================
# from setup_dataset.py
# ============================================================================
def setup_dataset(archive: Path) -> None:
    """Extract the Kaggle archive into dataset/ (was setup_dataset.py)."""
    archive, target = Path(archive), PROJECT_ROOT / "dataset"
    if not zipfile.is_zipfile(archive):
        raise SystemExit(f"Not a zip file: {archive}")
    with zipfile.ZipFile(archive) as z:
        members = [n for n in z.namelist() if n.startswith(("Training/", "Testing/"))]
        if not members:
            raise SystemExit("The archive has no Training/ and Testing/ folders.")
        z.extractall(target, members)
    print(f"Extracted {len(members)} entries into {target}")


# ============================================================================
# from main.py
# ============================================================================
def check(cfg: Config) -> None:
    device = get_device(cfg.device)
    print(f"Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    splits = {}
    for split in ("Training", "Testing"):
        splits[split] = scan_folder(cfg.data_dir / split)
        counts = Counter(CLASS_NAMES[y] for _, y in splits[split])
        print(f"{split}: {len(splits[split])} images {dict(counts)}")
    overlap = test_overlap(splits["Training"], splits["Testing"])
    if overlap:
        print(f"WARNING: {len(overlap)} test images also occur in Training: "
              f"{dict(Counter(n.split('/')[0] for n in overlap))}. See README.")

    x = torch.randn(2, 3, cfg.image_size, cfg.image_size, device=device)
    for name in MODEL_NAMES:
        model = build_model(name, pretrained=False).to(device).eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, len(CLASS_NAMES)), f"{name}: bad output {tuple(out.shape)}"
        total = sum(p.numel() for p in model.parameters())
        print(f"{name}: output {tuple(out.shape)}, {total / 1e6:.2f}M parameters")

    model = build_model("proposed", pretrained=False).to(device).eval()
    with torch.no_grad():
        tokens = model.backbone(x)
        gray = model.to_grayscale(x)
        local, global_ = model.local_branch(gray), model.global_branch(gray)
        fused = model.fusion(local, global_)
        mixed = model.ssm(tokens + fused[:, None])
    for label, tensor in (("Swin tokens", tokens), ("Grayscale", gray), ("Local FFT", local),
                          ("Global FFT", global_), ("Fused frequency", fused),
                          ("SSM output", mixed)):
        print(f"  {label:16s} {tuple(tensor.shape)}")
    print("All checks passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Brain tumor MRI classification")
    parser.add_argument("command", choices=("setup", "check", "train", "evaluate", "all"))
    parser.add_argument("--archive", type=Path, help="dataset zip for the setup command")
    parser.add_argument("--model", choices=(*MODEL_NAMES, "all"), default="all")
    parser.add_argument("--fresh", action="store_true", help="back up old runs and restart")
    parser.add_argument("--saliency", type=int, default=1, help="saliency images per class")
    add_config_args(parser)
    args = parser.parse_args()
    try:
        cfg = config_from_args(args)
        models = list(MODEL_NAMES) if args.model == "all" else [args.model]
        if args.command == "setup":
            if args.archive is None:
                raise ValueError("setup needs --archive path/to/archive.zip")
            setup_dataset(args.archive)
        if args.command == "check":
            check(cfg)
        if args.command in ("train", "all"):
            for name in models:
                train_model(name, cfg, args.fresh)
        if args.command in ("evaluate", "all"):
            evaluate_models(cfg, models, args.saliency)
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again (without --fresh) to resume.")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
