import os
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, models

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# =============================================================
# Configuration
# =============================================================
@dataclass
class Config:
    ITEM_MATERIAL: str = "cardboard"         # filter by material; set to "all" to keep everything
    
    LOCAL_ROOT: Path = Path("data")
    DATASET_DIR: Path = LOCAL_ROOT / "datasets"
    IMAGE_BASE: Path = LOCAL_ROOT / "query-crop" / "data"

    # Data fraction: 1.0 means use all data. If <1.0 we offer stratified balanced subsampling.
    FRACTION: float = 1.0

    # Imbalance handling strategy: 'none', 'loss', or 'sampler'
    BALANCE_STRATEGY: str = "loss"
    # If using sampler, an exponent <1 reduces how aggressive weighting is (0 -> no weighting, 1 -> full inverse-frequency)
    SAMPLER_EXP: float = 0.6

    BATCH_SIZE: int = 64
    EPOCHS: int = 50
    WARMUP_EPOCHS: int = 2                    # freeze backbone for first few epochs

    LR: float = 3e-4                          # base learning rate (head)
    LR_BACKBONE: float = 1e-5                 # learning rate for backbone once unfrozen
    WEIGHT_DECAY: float = 1e-4

    CKPT_DIR: Path = Path("checkpoints")
    CKPT_LAST: Path = CKPT_DIR / "last.pth"
    CKPT_BEST: Path = CKPT_DIR / "best.pth"

    IMAGE_SIZE: Tuple[int, int] = (224, 224)
    NUM_WORKERS_MAX: int = 8

    SEED: int = 42
    USE_AMP: bool = True                      # mixed precision if CUDA available


CFG = Config()

# =============================================================
# Utilities
# =============================================================

def set_seed(seed: int = 42):
    """Set seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def _auto_num_workers() -> int:
    cpu = os.cpu_count() or 2
    return min(CFG.NUM_WORKERS_MAX, max(2, cpu // 2))


# =============================================================
# Dataset
# =============================================================
class SCMDataset(torch.utils.data.Dataset):
    """Clean dataset.

    - Reads parquet with columns at least: query_crop, defect, item_material
    - Optional material filtering
    - Optional balanced stratified subsampling when FRACTION < 1.0
    """

    def __init__(
        self,
        parquet_path: Path,
        image_dir: Path,
        image_size: Tuple[int, int] = CFG.IMAGE_SIZE,
        transform: Optional[transforms.Compose] = None,
        item_material_filter: Optional[str] = None,
        fraction: float = 1.0,
        balance_fraction: bool = True,
    ):
        self.df = pd.read_parquet(parquet_path)

        if item_material_filter is not None and item_material_filter != "all":
            if isinstance(item_material_filter, str):
                self.df = self.df[self.df["item_material"] == item_material_filter]
            else:
                self.df = self.df[self.df["item_material"].isin(item_material_filter)]
        self.df = self.df.reset_index(drop=True)

        # Balanced stratified subsample only when fraction < 1.0
        if fraction < 1.0:
            if balance_fraction:
                pos_df = self.df[self.df["defect"] == 1]
                neg_df = self.df[self.df["defect"] == 0]
                n_pos_total, n_neg_total = len(pos_df), len(neg_df)
                if n_pos_total == 0 or n_neg_total == 0:
                    self.df = (
                        self.df.groupby(["defect"], group_keys=False)
                        .apply(lambda x: x.sample(frac=fraction, random_state=CFG.SEED) if len(x) > 0 else x)
                        .reset_index(drop=True)
                    )
                else:
                    # keep balanced sample sizes based on the smaller class
                    n_min = min(n_pos_total, n_neg_total)
                    n_each = max(1, int(round(n_min * fraction)))
                    pos_sample = pos_df.sample(n=min(n_each, n_pos_total), random_state=CFG.SEED)
                    neg_sample = neg_df.sample(n=min(n_each, n_neg_total), random_state=CFG.SEED)
                    self.df = pd.concat([pos_sample, neg_sample], axis=0).sample(frac=1.0, random_state=CFG.SEED).reset_index(drop=True)
            else:
                self.df = (
                    self.df.groupby(["defect"], group_keys=False)
                    .apply(lambda x: x.sample(frac=fraction, random_state=CFG.SEED) if len(x) > 0 else x)
                    .reset_index(drop=True)
                )

        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.transform = transform or transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.n_pos = int((self.df["defect"] == 1).sum())
        self.n_neg = int((self.df["defect"] == 0).sum())

    def __len__(self):
        return len(self.df)

    def _open_image_safe(self, path: Path) -> Image.Image:
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except Exception:
            c, h, w = 3, self.image_size[0], self.image_size[1]
            return Image.fromarray(np.zeros((h, w, c), dtype=np.uint8))

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        filename = Path(row["query_crop"]).name
        img_path = self.image_dir / filename
        if not img_path.exists():
            matches = list(self.image_dir.rglob(filename))
            if matches:
                img_path = matches[0]
        img = self._open_image_safe(img_path)
        x = self.transform(img)
        y = torch.tensor(bool(row["defect"]), dtype=torch.float32)
        return x, y


# =============================================================
# Data loaders
# =============================================================

def get_loader(
    subset: str = "train",
    batch_size: int = CFG.BATCH_SIZE,
    item_material: str = CFG.ITEM_MATERIAL,
    image_base: Path = CFG.IMAGE_BASE,
    fraction: float = 1.0,
):
    parquet_map = {
        "train": CFG.DATASET_DIR / "query-train.parquet",
        "validation": CFG.DATASET_DIR / "query-validation.parquet",
        "test": CFG.DATASET_DIR / "query-test.parquet",
    }

    candidate_dirs = [
        image_base / subset / "query-data" / "crop",
        image_base / subset / "crop",
        image_base / subset,
    ]
    image_dir = next((d for d in candidate_dirs if d.exists()), None)
    if image_dir is None:
        raise FileNotFoundError(f"Cannot find image folder for {subset}")

    # Strong-but-safe augmentations for training; clean transforms for val/test
    if subset == "train":
        train_tfms = [
            transforms.Resize(CFG.IMAGE_SIZE),
            transforms.RandomResizedCrop(CFG.IMAGE_SIZE[0], scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
        try:
            # If available, use RandAugment for extra robustness
            from torchvision.transforms import RandAugment
            train_tfms.insert(2, RandAugment())
        except Exception:
            pass
        transform = transforms.Compose(train_tfms)
    else:
        transform = transforms.Compose([
            transforms.Resize(CFG.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    dataset = SCMDataset(
        parquet_map[subset],
        image_dir,
        transform=transform,
        item_material_filter=item_material,
        fraction=fraction,
        balance_fraction=True,
    )

    print(f"[{subset}] Using {len(dataset)} samples | pos={dataset.n_pos} neg={dataset.n_neg} (material={item_material})")

    sampler = None
    if subset == "train" and CFG.BALANCE_STRATEGY == "sampler":
        # Build per-sample weights using inverse frequency, with exponent to control aggressiveness.
        labels = dataset.df["defect"].astype(int).values
        class_counts = np.bincount(labels)
        # avoid division by zero
        class_counts = np.where(class_counts == 0, 1, class_counts)
        inv_freq = 1.0 / class_counts
        sample_weights = inv_freq[labels] ** CFG.SAMPLER_EXP
        sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(subset == "train" and sampler is None),
        sampler=sampler,
        num_workers=_auto_num_workers(),
        pin_memory=torch.cuda.is_available(),
    )

    return loader, dataset


# =============================================================
# Model
# =============================================================
class ResNetDefectModel(nn.Module):
    """ResNet50 with a modern head. Full backbone fine-tuning after warmup."""

    def __init__(self, pretrained: bool = True, dropout_p: float = 0.3):
        super().__init__()
        self.backbone = models.resnet50(pretrained=pretrained)
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(in_feats, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        feats = self.backbone(x)
        out = self.head(feats)
        return out


def freeze_backbone(model: ResNetDefectModel, freeze: bool = True):
    for p in model.backbone.parameters():
        p.requires_grad = not (freeze)


# =============================================================
# Threshold search
# =============================================================

def find_best_threshold(labels: np.ndarray, probs: np.ndarray) -> Tuple[float, dict]:
    """Find threshold maximizing F1 on validation set.
    Returns threshold and dict of metrics at that threshold.
    """
    labels = labels.astype(int).ravel()
    probs = probs.ravel()

    # Candidate thresholds from unique probabilities + a small grid
    uniq = np.unique(probs)
    grid = np.linspace(0.05, 0.95, 19)
    candidates = np.unique(np.concatenate([uniq, grid]))

    best_thr, best_f1, best_stats = 0.5, -1.0, {}
    for t in candidates:
        preds = (probs >= t).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            acc = accuracy_score(labels, preds)
            prec = precision_score(labels, preds, zero_division=0)
            rec = recall_score(labels, preds, zero_division=0)
            cm = confusion_matrix(labels, preds)
            best_thr = float(t)
            best_stats = {
                "f1": float(f1),
                "acc": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "cm": cm,
            }
    return best_thr, best_stats


# =============================================================
# Training & Evaluation
# =============================================================

def train_one_epoch(model, loader, criterion, optimizer, device, scaler: Optional[torch.amp.GradScaler] = None):
    model.train()
    running_loss = 0.0
    pbar = tqdm(enumerate(loader), total=len(loader), desc="Train")
    for i, (imgs, labels) in pbar:
        imgs = imgs.to(device)
        labels = labels.unsqueeze(1).to(device)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix({"batch_loss": f"{loss.item():.4f}"})

    return running_loss / max(1, len(loader))


def evaluate(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    all_labels, all_probs = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.unsqueeze(1).to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            val_loss += loss.item()

            probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy().ravel())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0).astype(int)

    # Adaptive threshold based on F1
    thr, stats = find_best_threshold(all_labels, all_probs)
    preds = (all_probs >= thr).astype(int)

    report = classification_report(all_labels, preds, zero_division=0)
    cm = confusion_matrix(all_labels, preds)

    metrics = {
        "val_loss": val_loss / max(1, len(loader)),
        "acc": accuracy_score(all_labels, preds),
        "precision": precision_score(all_labels, preds, zero_division=0),
        "recall": recall_score(all_labels, preds, zero_division=0),
        "f1": f1_score(all_labels, preds, zero_division=0),
        "threshold": thr,
        "cm": cm,
        "report": report,
    }
    return metrics


# =============================================================
# Main
# =============================================================
if __name__ == "__main__":
    set_seed(CFG.SEED)
    ensure_dir(CFG.CKPT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    # Loaders
    train_loader, train_ds = get_loader(
        "train", batch_size=CFG.BATCH_SIZE, item_material=CFG.ITEM_MATERIAL, fraction=CFG.FRACTION
    )
    val_loader, val_ds = get_loader(
        "validation", batch_size=CFG.BATCH_SIZE, item_material=CFG.ITEM_MATERIAL, fraction=CFG.FRACTION
    )

    # Model
    model = ResNetDefectModel(pretrained=True, dropout_p=0.3).to(device)

    # Warmup: freeze backbone then unfreeze later
    freeze_backbone(model, freeze=True)

    # Criterion: choose based on strategy
    if CFG.BALANCE_STRATEGY == "loss":
        # compute pos_weight = neg / pos (if pos==0 fallback to 1.0)
        n_pos = max(1, train_ds.n_pos)
        n_neg = max(1, train_ds.n_neg)
        pos_w = float(n_neg) / float(n_pos)
        pos_weight = torch.tensor([pos_w], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print(f"Using BCEWithLogitsLoss with pos_weight={pos_w:.4f} (neg={n_neg}, pos={n_pos})")
    else:
        criterion = nn.BCEWithLogitsLoss()

    # Optimizers for two phases
    head_params = list(model.head.parameters())
    backbone_params = list(model.backbone.parameters())

    optimizer = optim.AdamW([
        {"params": head_params, "lr": CFG.LR},
        {"params": backbone_params, "lr": 0.0},  # frozen initially
    ], weight_decay=CFG.WEIGHT_DECAY)

    scaler = torch.amp.GradScaler(device_type="cuda") if (use_cuda and CFG.USE_AMP) else None

    # Optionally resume
    start_epoch = 0
    best_f1 = -1.0
    if CFG.CKPT_LAST.exists():
        try:
            ckpt = torch.load(CFG.CKPT_LAST, map_location=device)
            model.load_state_dict(ckpt["model_state"])  # safe to load
            if "optim_state" in ckpt:
                optimizer.load_state_dict(ckpt["optim_state"]) 
            if scaler is not None and "scaler_state" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state"])
            start_epoch = ckpt.get("epoch", -1) + 1
            best_f1 = ckpt.get("best_f1", best_f1)
            print(f"Resumed from epoch {start_epoch} (best_f1={best_f1:.4f})")
        except Exception as e:
            print("Failed to resume:", e)

    # Training loop
    for epoch in range(start_epoch, CFG.EPOCHS):
        epoch_start = time.time()

        # Unfreeze backbone after warmup
        if epoch == CFG.WARMUP_EPOCHS:
            freeze_backbone(model, freeze=False)
            # Activate backbone learning rate
            for pg in optimizer.param_groups:
                # set lr for backbone param group (the one with lr 0.0)
                if pg.get("lr", None) == 0.0:
                    pg["lr"] = CFG.LR_BACKBONE
            print("Unfroze backbone; fine-tuning entire network.")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        metrics = evaluate(model, val_loader, criterion, device)

        elapsed = time.time() - epoch_start
        print(f"Epoch {epoch+1}/{CFG.EPOCHS} finished in {elapsed:.1f}s")
        print(
            f"Train Loss={train_loss:.4f} | Val Loss={metrics['val_loss']:.4f} | Acc={metrics['acc']:.4f} | "
            f"Precision={metrics['precision']:.4f} | Recall={metrics['recall']:.4f} | F1={metrics['f1']:.4f} | Thr={metrics['threshold']:.3f}"
        )
        print("Confusion Matrix:\n", metrics["cm"])
        print("Classification Report:", metrics["report"])  # already a string

        # ---- Checkpointing ----
        payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "best_f1": float(max(best_f1, metrics["f1"]))
        }
        if scaler is not None:
            payload["scaler_state"] = scaler.state_dict()

        # Save last
        torch.save(payload, CFG.CKPT_LAST)
        print("💾 Saved last checkpoint →", CFG.CKPT_LAST)

        # Save best (by F1)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            payload_best = {
                **payload,
                "best_threshold": float(metrics["threshold"]),
                "best_metrics": {
                    k: (float(v) if not isinstance(v, np.ndarray) else v.tolist())
                    for k, v in metrics.items()
                    if k not in {"report"}
                },
            }
            torch.save(payload_best, CFG.CKPT_BEST)
            print("New BEST checkpoint (F1 ↑) saved →", CFG.CKPT_BEST)

    print("Training complete.")
    print("Best model stored at:", CFG.CKPT_BEST)
