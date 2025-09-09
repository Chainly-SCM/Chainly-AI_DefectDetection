import os
import time
import signal
import sys
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, Union

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, models

# AutoGluon imports
try:
    from autogluon.multimodal import MultiModalPredictor
    AUTOGLUON_AVAILABLE = True
except ImportError:
    print("⚠️  AutoGluon not available. Install with: pip install autogluon")
    AUTOGLUON_AVAILABLE = False

# HuggingFace transformers for ViT-DINOv2
try:
    from transformers import Dinov2Model, Dinov2Config
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("⚠️  Transformers not available. Install with: pip install transformers")
    TRANSFORMERS_AVAILABLE = False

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
    # Model selection: 'efficientnet', 'vit', 'autogluon'
    MODEL_TYPE: str = "vit"
    
    ITEM_MATERIAL: str = "cardboard"         # filter by material; set to "all" to keep everything
    TARGET_COLUMN: str = "major_defect"      # Changed from "defect" to "major_defect"
    
    LOCAL_ROOT: Path = Path("data")
    DATASET_DIR: Path = LOCAL_ROOT / "datasets"
    IMAGE_BASE: Path = LOCAL_ROOT / "query-crop" / "data"

    # Data fraction: 1.0 means use all data. If <1.0 we offer stratified balanced subsampling.
    FRACTION: float = 1.0

    # Imbalance handling strategy: 'none', 'loss_weight', 'sampler', or 'both'
    BALANCE_STRATEGY: str = "both"
    SAMPLING_STRATEGY: str = "oversample"
    SAMPLER_SMOOTHING: float = 0.7
    POS_WEIGHT_FACTOR: float = 2.0  # Increased for better handling of severe imbalance

    # Model-specific configurations
    # EfficientNet configs
    EFFICIENTNET_BATCH_SIZE: int = 64
    EFFICIENTNET_EPOCHS: int = 100
    EFFICIENTNET_LR: float = 5e-6
    EFFICIENTNET_LR_BACKBONE: float = 1e-5
    EFFICIENTNET_IMAGE_SIZE: Tuple[int, int] = (224, 224)
    
    # ViT configs (DINOv2)
    VIT_BATCH_SIZE: int = 16
    VIT_EPOCHS: int = 100
    VIT_LR: float = 5e-6
    VIT_LR_BACKBONE: float = 1e-6
    VIT_IMAGE_SIZE: Tuple[int, int] = (1024, 1024)
    VIT_PATCH_SIZE: int = 14
    
    # AutoGluon configs
    AUTOGLUON_TIME_LIMIT: int = 3600  # 1 hour
    AUTOGLUON_EPOCHS: int = 10
    AUTOGLUON_BATCH_SIZE: int = 16
    
    WARMUP_EPOCHS: int = 2
    WEIGHT_DECAY: float = 1e-4

    CKPT_DIR: Path = Path("checkpoints")
    CKPT_LAST: Path = CKPT_DIR / "last.pth"
    CKPT_BEST: Path = CKPT_DIR / "best.pth"
    CKPT_PROTOTYPE: Path = CKPT_DIR / "prototype.pth"
    
    # AutoGluon output directory
    AUTOGLUON_DIR: Path = Path("autogluon_models")

    NUM_WORKERS_MAX: int = 8
    SEED: int = 42
    USE_AMP: bool = True

    @property
    def batch_size(self) -> int:
        """Get batch size based on model type."""
        if self.MODEL_TYPE == "vit":
            return self.VIT_BATCH_SIZE
        elif self.MODEL_TYPE == "autogluon":
            return self.AUTOGLUON_BATCH_SIZE
        else:
            return self.EFFICIENTNET_BATCH_SIZE
    
    @property
    def epochs(self) -> int:
        """Get epochs based on model type."""
        if self.MODEL_TYPE == "vit":
            return self.VIT_EPOCHS
        elif self.MODEL_TYPE == "autogluon":
            return self.AUTOGLUON_EPOCHS
        else:
            return self.EFFICIENTNET_EPOCHS
    
    @property
    def learning_rate(self) -> float:
        """Get learning rate based on model type."""
        if self.MODEL_TYPE == "vit":
            return self.VIT_LR
        else:
            return self.EFFICIENTNET_LR
    
    @property
    def learning_rate_backbone(self) -> float:
        """Get backbone learning rate based on model type."""
        if self.MODEL_TYPE == "vit":
            return self.VIT_LR_BACKBONE
        else:
            return self.EFFICIENTNET_LR_BACKBONE
    
    @property
    def image_size(self) -> Tuple[int, int]:
        """Get image size based on model type."""
        if self.MODEL_TYPE == "vit":
            return self.VIT_IMAGE_SIZE
        else:
            return self.EFFICIENTNET_IMAGE_SIZE


CFG = Config()

# Global variable to handle interruption
interrupted = False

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
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)


def _auto_num_workers() -> int:
    """Automatically determine optimal number of workers."""
    cpu = os.cpu_count() or 2
    return min(CFG.NUM_WORKERS_MAX, max(2, cpu // 2))


def signal_handler(signum, frame):
    """Handle interruption signals and save prototype model."""
    global interrupted
    print(f"\n⚠️  Training interrupted by signal {signum}! Saving prototype...")
    interrupted = True


def save_prototype_model(model, optimizer, epoch, best_f1, scaler=None):
    """Save a prototype model when training is interrupted."""
    ensure_dir(CFG.CKPT_DIR)
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "best_f1": float(best_f1),
        "interrupted": True,
        "timestamp": time.time(),
        "model_type": CFG.MODEL_TYPE,
        "target_column": CFG.TARGET_COLUMN,
    }
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    
    torch.save(payload, CFG.CKPT_PROTOTYPE)
    print(f"💾 Prototype model saved → {CFG.CKPT_PROTOTYPE}")


def calculate_class_weights(n_pos: int, n_neg: int) -> Dict[str, float]:
    """Calculate class weights for imbalance handling."""
    total = n_pos + n_neg
    
    if n_pos == 0 or n_neg == 0:
        return {
            "pos_weight": 1.0,
            "class_0_weight": 1.0,
            "class_1_weight": 1.0,
            "imbalance_ratio": 1.0
        }
    
    pos_weight = (n_neg / n_pos) * CFG.POS_WEIGHT_FACTOR
    class_0_weight = total / (2 * n_neg)
    class_1_weight = total / (2 * n_pos)
    imbalance_ratio = max(n_pos, n_neg) / min(n_pos, n_neg)
    
    return {
        "pos_weight": pos_weight,
        "class_0_weight": class_0_weight,
        "class_1_weight": class_1_weight,
        "imbalance_ratio": imbalance_ratio
    }


# =============================================================
# Dataset
# =============================================================
class SCMDataset(torch.utils.data.Dataset):
    """Dataset for defect detection with multi-model support."""

    def __init__(
        self,
        parquet_path: Path,
        image_dir: Path,
        image_size: Tuple[int, int] = None,
        transform: Optional[transforms.Compose] = None,
        item_material_filter: Optional[str] = None,
        fraction: float = 1.0,
        balance_fraction: bool = True,
        for_autogluon: bool = False,
        target_column: str = "major_defect",  # Changed from "defect"
    ):
        self.df = pd.read_parquet(parquet_path)
        self.for_autogluon = for_autogluon
        self.target_column = target_column
        
        print(f"📊 Loaded {len(self.df)} samples from {parquet_path}")
        print(f"🎯 Using target column: '{target_column}'")
        
        # Check if target column exists
        if target_column not in self.df.columns:
            print(f"⚠️  Warning: Column '{target_column}' not found. Available columns: {list(self.df.columns)}")
            # Fallback to 'defect' if major_defect doesn't exist
            if 'defect' in self.df.columns:
                self.target_column = 'defect'
                print(f"🔄 Falling back to column: '{self.target_column}'")
            else:
                raise ValueError(f"Neither '{target_column}' nor 'defect' columns found in dataset")

        # Apply material filter
        if item_material_filter is not None and item_material_filter != "all":
            original_size = len(self.df)
            if isinstance(item_material_filter, str):
                self.df = self.df[self.df["item_material"] == item_material_filter]
            else:
                self.df = self.df[self.df["item_material"].isin(item_material_filter)]
            self.df = self.df.reset_index(drop=True)
            print(f"🔍 After material filter '{item_material_filter}': {len(self.df)} samples "
                  f"({original_size - len(self.df)} removed)")

        # Calculate initial class distribution
        # Convert boolean to int if needed
        if self.df[self.target_column].dtype == bool:
            self.df[self.target_column] = self.df[self.target_column].astype(int)
        
        self.n_pos = int((self.df[self.target_column] == 1).sum())
        self.n_neg = int((self.df[self.target_column] == 0).sum())
        
        print(f"📈 Initial class distribution: pos={self.n_pos}, neg={self.n_neg} "
              f"(ratio={self.n_neg/max(1, self.n_pos):.2f}:1)")

        # Balanced stratified subsample only when fraction < 1.0
        if fraction < 1.0:
            original_size = len(self.df)
            if balance_fraction:
                self._apply_balanced_subsampling(fraction)
            else:
                self.df = (
                    self.df.groupby([self.target_column], group_keys=False)
                    .apply(lambda x: x.sample(frac=fraction, random_state=CFG.SEED) if len(x) > 0 else x)
                    .reset_index(drop=True)
                )
            
            # Recalculate class counts after subsampling
            self.n_pos = int((self.df[self.target_column] == 1).sum())
            self.n_neg = int((self.df[self.target_column] == 0).sum())
            print(f"📉 After fraction sampling ({fraction}): {len(self.df)} samples "
                  f"({original_size - len(self.df)} removed)")
            print(f"📈 Final class distribution: pos={self.n_pos}, neg={self.n_neg}")

        self.image_dir = Path(image_dir)
        self.image_size = image_size or CFG.image_size
        self.transform = transform or self._get_default_transform()

        # Store class weights for potential use
        self.class_weights = calculate_class_weights(self.n_pos, self.n_neg)
        
        # For AutoGluon, prepare image paths
        if self.for_autogluon:
            self._prepare_autogluon_paths()
        
    def _prepare_autogluon_paths(self):
        """Prepare absolute image paths for AutoGluon."""
        def get_image_path(row):
            filename = Path(row["query_crop"]).name
            img_path = self.image_dir / filename
            
            if not img_path.exists():
                matches = list(self.image_dir.rglob(filename))
                if matches:
                    img_path = matches[0]
            
            return str(img_path.absolute()) if img_path.exists() else str(img_path)
        
        self.df["image_path"] = self.df.apply(get_image_path, axis=1)
        
    def _apply_balanced_subsampling(self, fraction: float):
        """Apply balanced subsampling to maintain class balance."""
        pos_df = self.df[self.df[self.target_column] == 1]
        neg_df = self.df[self.df[self.target_column] == 0]
        n_pos_total, n_neg_total = len(pos_df), len(neg_df)
        
        if n_pos_total == 0 or n_neg_total == 0:
            self.df = (
                self.df.groupby([self.target_column], group_keys=False)
                .apply(lambda x: x.sample(frac=fraction, random_state=CFG.SEED) if len(x) > 0 else x)
                .reset_index(drop=True)
            )
        else:
            n_min = min(n_pos_total, n_neg_total)
            n_each = max(1, int(round(n_min * fraction)))
            
            pos_sample = pos_df.sample(n=min(n_each, n_pos_total), random_state=CFG.SEED)
            neg_sample = neg_df.sample(n=min(n_each, n_neg_total), random_state=CFG.SEED)
            
            self.df = pd.concat([pos_sample, neg_sample], axis=0).sample(
                frac=1.0, random_state=CFG.SEED
            ).reset_index(drop=True)

    def _get_default_transform(self):
        """Get default image transforms."""
        return transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def get_class_distribution(self) -> Dict[str, int]:
        """Get current class distribution."""
        return {"positive": self.n_pos, "negative": self.n_neg}

    def get_sample_weights(self) -> np.ndarray:
        """Get sample weights for WeightedRandomSampler."""
        labels = self.df[self.target_column].values
        
        # Calculate weights based on inverse class frequency
        pos_weight = 1.0 / max(1, self.n_pos)
        neg_weight = 1.0 / max(1, self.n_neg)
        
        # Apply smoothing to prevent extreme weights
        sample_weights = np.where(labels == 1, pos_weight, neg_weight)
        sample_weights = sample_weights ** CFG.SAMPLER_SMOOTHING
        
        # Normalize weights to have mean = 1
        sample_weights = sample_weights / sample_weights.mean()
        
        print(f"📊 Sample weights statistics:")
        print(f"   - Positive class weight: {pos_weight:.4f} (smoothed: {(pos_weight ** CFG.SAMPLER_SMOOTHING):.4f})")
        print(f"   - Negative class weight: {neg_weight:.4f} (smoothed: {(neg_weight ** CFG.SAMPLER_SMOOTHING):.4f})")
        print(f"   - Weight range: [{sample_weights.min():.4f}, {sample_weights.max():.4f}]")
        
        return sample_weights

    def get_autogluon_dataframe(self) -> pd.DataFrame:
        """Get DataFrame formatted for AutoGluon."""
        if not self.for_autogluon:
            raise ValueError("Dataset not initialized for AutoGluon")
        return self.df[["image_path", self.target_column]].copy()

    def __len__(self):
        return len(self.df)

    def _open_image_safe(self, path: Path) -> Image.Image:
        """Safely open image with fallback to dummy image."""
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except Exception as e:
            print(f"⚠️  Warning: Failed to load image {path}: {e}")
            h, w = self.image_size[0], self.image_size[1]
            return Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8))

    def __getitem__(self, idx: int):
        if self.for_autogluon:
            # AutoGluon handles data loading internally
            raise NotImplementedError("Use get_autogluon_dataframe() for AutoGluon")
            
        row = self.df.iloc[idx]
        filename = Path(row["query_crop"]).name
        img_path = self.image_dir / filename
        
        if not img_path.exists():
            matches = list(self.image_dir.rglob(filename))
            if matches:
                img_path = matches[0]
        
        img = self._open_image_safe(img_path)
        x = self.transform(img)
        y = torch.tensor(float(row[self.target_column]), dtype=torch.float32)
        return x, y


# =============================================================
# Data loaders
# =============================================================

def create_weighted_sampler(dataset: SCMDataset, strategy: str = "oversample") -> Optional[Tuple[WeightedRandomSampler, int]]:
    """Create a WeightedRandomSampler for handling class imbalance.
    
    Returns:
        Tuple of (sampler, effective_dataset_size) or None if no sampling needed
    """
    n_pos, n_neg = dataset.n_pos, dataset.n_neg
    
    if n_pos == 0 or n_neg == 0:
        print("⚠️  Warning: Only one class found in dataset, no sampling applied")
        return None, len(dataset)
    
    print(f"🎯 Creating weighted sampler - Class distribution: pos={n_pos}, neg={n_neg}")
    
    sample_weights = dataset.get_sample_weights()
    
    if strategy == "oversample":
        # For severe imbalance, oversample to balance the classes better
        min_class_size = min(n_pos, n_neg)
        max_class_size = max(n_pos, n_neg)
        
        # Target: make minority class appear more frequently
        # Effective dataset size = balance between original size and fully balanced size
        target_minority_ratio = 0.3  # Target 30% minority class instead of ~5%
        effective_dataset_size = int(max_class_size / (1 - target_minority_ratio))
        
        num_samples = min(effective_dataset_size, len(dataset) * 2)  # Cap at 2x original size
        replacement = True
        
        print(f"📈 Oversampling strategy:")
        print(f"   - Original dataset size: {len(dataset)}")
        print(f"   - Target samples per epoch: {num_samples}")
        print(f"   - Effective minority ratio: ~{target_minority_ratio:.1%}")
        
    elif strategy == "undersample":
        # Undersample to balance classes
        target_size = 2 * min(n_pos, n_neg)
        num_samples = min(target_size, len(dataset))
        replacement = False
        
        print(f"📉 Undersampling strategy:")
        print(f"   - Original dataset size: {len(dataset)}")
        print(f"   - Target samples per epoch: {num_samples}")
        print(f"   - Balanced classes: ~{min(n_pos, n_neg)} each")
        
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples,
        replacement=replacement
    )
    
    print(f"✅ WeightedRandomSampler created: {num_samples} samples, replacement={replacement}")
    return sampler, num_samples


def get_loader(
    subset: str = "train",
    batch_size: int = None,
    item_material: str = CFG.ITEM_MATERIAL,
    image_base: Path = CFG.IMAGE_BASE,
    fraction: float = 1.0,
    for_autogluon: bool = False,
) -> Tuple[Union[DataLoader, pd.DataFrame], SCMDataset]:
    """Create data loader with model-specific configurations."""
    
    if batch_size is None:
        batch_size = CFG.batch_size
    
    parquet_map = {
        "train": CFG.DATASET_DIR / "query-train.parquet",
        "validation": CFG.DATASET_DIR / "query-validation.parquet",
        "test": CFG.DATASET_DIR / "query-test.parquet",
    }

    # Find image directory
    candidate_dirs = [
        image_base / subset / "query-data" / "crop",
        image_base / subset / "crop",
        image_base / subset,
    ]
    image_dir = next((d for d in candidate_dirs if d.exists()), None)
    if image_dir is None:
        raise FileNotFoundError(f"Cannot find image folder for {subset}. Tried: {candidate_dirs}")

    # Set up transforms based on model type and subset
    image_size = CFG.image_size
    
    if subset == "train" and not for_autogluon:
        if CFG.MODEL_TYPE == "vit":
            # ViT transforms for high-resolution input
            train_transforms = [
                transforms.Resize((image_size[0] + 32, image_size[1] + 32)),  # Slightly larger for crop
                transforms.RandomResizedCrop(image_size[0], scale=(0.85, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        else:
            # EfficientNet transforms
            train_transforms = [
                transforms.Resize(image_size),
                transforms.RandomResizedCrop(image_size[0], scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.03),
                transforms.RandomGrayscale(p=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        
        transform = transforms.Compose(train_transforms)
    else:
        # Clean transforms for validation/test
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    # Create dataset
    dataset = SCMDataset(
        parquet_map[subset],
        image_dir,
        image_size=image_size,
        transform=transform,
        item_material_filter=item_material,
        fraction=fraction,
        balance_fraction=True,
        for_autogluon=for_autogluon,
        target_column=CFG.TARGET_COLUMN,  # Use the configured target column
    )

    print(f"🗂️  [{subset}] Dataset ready: {len(dataset)} samples | "
          f"pos={dataset.n_pos} neg={dataset.n_neg} (material={item_material})")

    # Return DataFrame for AutoGluon
    if for_autogluon:
        return dataset.get_autogluon_dataframe(), dataset

    # Create sampler for training if imbalance handling is enabled
    sampler = None
    shuffle = True
    effective_dataset_size = len(dataset)
    
    if subset == "train" and CFG.BALANCE_STRATEGY in ["sampler", "both"]:
        sampler_result = create_weighted_sampler(dataset, CFG.SAMPLING_STRATEGY)
        if sampler_result is not None:
            sampler, effective_dataset_size = sampler_result
            shuffle = False

    # Calculate expected number of batches
    expected_batches = effective_dataset_size // batch_size + (1 if effective_dataset_size % batch_size > 0 else 0)
    if subset == "train" and sampler is not None:
        print(f"📊 Expected batches per epoch: {expected_batches} (effective dataset size: {effective_dataset_size})")

    # Create data loader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=_auto_num_workers(),
        pin_memory=torch.cuda.is_available(),
        drop_last=(subset == "train"),
        persistent_workers=True if _auto_num_workers() > 0 else False,
    )

    return loader, dataset


# =============================================================
# Models
# =============================================================

class EfficientNetDefectModel(nn.Module):
    """EfficientNet-B3 with a modern head for defect detection."""

    def __init__(self, pretrained: bool = True, dropout_p: float = 0.3):
        super().__init__()
        self.backbone = models.efficientnet_b3(pretrained=pretrained)
        in_feats = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        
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
        """Forward pass through backbone and head."""
        feats = self.backbone(x)
        out = self.head(feats)
        return out


class ViTDefectModel(nn.Module):
    """Vision Transformer with DINOv2 pretraining for defect detection."""

    def __init__(self, pretrained: bool = True, dropout_p: float = 0.1):
        super().__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required for ViT model")
        
        # Load DINOv2 ViT-Small model
        if pretrained:
            model_name = "facebook/dinov2-small"
            self.backbone = Dinov2Model.from_pretrained(model_name)
        else:
            config = Dinov2Config(
                hidden_size=384,  # ViT-Small hidden size
                num_hidden_layers=12,
                num_attention_heads=6,
                intermediate_size=1536,
                patch_size=CFG.VIT_PATCH_SIZE,
                image_size=CFG.VIT_IMAGE_SIZE[0],
            )
            self.backbone = Dinov2Model(config)
        
        # Classification head
        hidden_size = self.backbone.config.hidden_size  # 384 for ViT-Small
        
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(64, 1),
        )
        
        # Initialize head weights
        self._init_head_weights()
    
    def _init_head_weights(self):
        """Initialize head weights."""
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        """Forward pass through backbone and head."""
        # DINOv2 forward pass
        outputs = self.backbone(x)
        
        # Use CLS token ([CLS] token is at index 0)
        cls_token = outputs.last_hidden_state[:, 0]  # Shape: [batch_size, hidden_size]
        
        # Classification head
        out = self.head(cls_token)
        return out


def create_model(model_type: str = "efficientnet", pretrained: bool = True) -> nn.Module:
    """Create model based on specified type."""
    if model_type == "efficientnet":
        return EfficientNetDefectModel(pretrained=pretrained, dropout_p=0.3)
    elif model_type == "vit":
        return ViTDefectModel(pretrained=pretrained, dropout_p=0.1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def freeze_backbone(model: Union[EfficientNetDefectModel, ViTDefectModel], freeze: bool = True):
    """Freeze or unfreeze the backbone parameters."""
    if isinstance(model, EfficientNetDefectModel):
        for name, param in model.backbone.named_parameters():
            if not name.startswith('classifier'):
                param.requires_grad = not freeze
    elif isinstance(model, ViTDefectModel):
        for param in model.backbone.parameters():
            param.requires_grad = not freeze
    else:
        raise ValueError(f"Unknown model type: {type(model)}")
    
    status = "frozen" if freeze else "unfrozen"
    model_name = "EfficientNet" if isinstance(model, EfficientNetDefectModel) else "ViT-DINOv2"
    print(f"🔒 {model_name} backbone {status}")


# =============================================================
# Loss function
# =============================================================

def create_criterion(train_dataset: SCMDataset, device: torch.device) -> nn.Module:
    """Create appropriate loss function based on balance strategy."""
    if CFG.BALANCE_STRATEGY in ["loss_weight", "both"]:
        class_weights = train_dataset.class_weights
        pos_weight = torch.tensor([class_weights["pos_weight"]], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        print(f"📊 Using weighted BCEWithLogitsLoss:")
        print(f"   - pos_weight: {class_weights['pos_weight']:.4f}")
        print(f"   - imbalance_ratio: {class_weights['imbalance_ratio']:.2f}")
        
    else:
        criterion = nn.BCEWithLogitsLoss()
        print("📊 Using standard BCEWithLogitsLoss (no class weighting)")
    
    return criterion


# =============================================================
# Threshold search
# =============================================================

def find_best_threshold(labels: np.ndarray, probs: np.ndarray, metric="f1") -> Tuple[float, Dict[str, Any]]:
    """Find optimal threshold maximizing the specified metric."""
    labels = labels.astype(int).ravel()
    probs = probs.ravel()

    unique_probs = np.unique(probs)
    grid_thresholds = np.linspace(0.05, 0.95, 19)
    candidates = np.unique(np.concatenate([unique_probs, grid_thresholds]))
    candidates = candidates[(candidates >= 0.01) & (candidates <= 0.99)]

    best_threshold, best_score, best_stats = 0.5, -1.0, {}
    
    for threshold in candidates:
        preds = (probs >= threshold).astype(int)
        
        acc = accuracy_score(labels, preds)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)
        
        metric_scores = {
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "accuracy": acc
        }
        
        if metric not in metric_scores:
            raise ValueError(f"Unknown metric: {metric}. Choose from {list(metric_scores.keys())}")
            
        score = metric_scores[metric]
        
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            cm = confusion_matrix(labels, preds)
            best_stats = {
                "f1": float(f1),
                "acc": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "cm": cm,
                "threshold": best_threshold,
            }
    return best_threshold, best_stats


# =============================================================
# Training & Evaluation
# =============================================================

def train_one_epoch(model, loader, criterion, optimizer, device, scaler: Optional[torch.cuda.amp.GradScaler] = None):
    """Train model for one epoch with proper error handling."""
    model.train()
    running_loss = 0.0
    num_batches = len(loader)
    
    pbar = tqdm(loader, desc="Training", leave=False, dynamic_ncols=True)
    
    for batch_idx, (imgs, labels) in enumerate(pbar):
        if interrupted:
            print("\n🛑 Training interrupted during epoch")
            break
            
        try:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.unsqueeze(1).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            
            # Forward pass with mixed precision if enabled
            if scaler is not None:
                with torch.cuda.amp.autocast():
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
            
            # Update progress bar
            avg_loss = running_loss / (batch_idx + 1)
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "avg": f"{avg_loss:.4f}"
            })
            
        except Exception as e:
            print(f"\n❌ Error in training batch {batch_idx}: {e}")
            continue

    return running_loss / max(1, num_batches)


def evaluate(model, loader, criterion, device, threshold_metric="f1"):
    """Evaluate model on validation/test set with comprehensive metrics."""
    model.eval()
    val_loss = 0.0
    all_labels, all_probs = [], []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Evaluating", leave=False, dynamic_ncols=True)
        for imgs, labels in pbar:
            try:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.unsqueeze(1).to(device, non_blocking=True)
                
                # Forward pass
                logits = model(imgs)
                loss = criterion(logits, labels)
                val_loss += loss.item()

                # Collect predictions and labels
                probs = torch.sigmoid(logits).detach().cpu().numpy().ravel()
                all_probs.append(probs)
                all_labels.append(labels.cpu().numpy().ravel())
                
            except Exception as e:
                print(f"\n❌ Error in evaluation batch: {e}")
                continue

    # Concatenate all predictions
    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0).astype(int)

    # Find best threshold and calculate metrics
    best_threshold, threshold_stats = find_best_threshold(all_labels, all_probs, threshold_metric)
    
    # Calculate metrics with best threshold
    preds = (all_probs >= best_threshold).astype(int)
    report = classification_report(all_labels, preds, zero_division=0)
    cm = confusion_matrix(all_labels, preds)

    metrics = {
        "val_loss": val_loss / max(1, len(loader)),
        "acc": accuracy_score(all_labels, preds),
        "precision": precision_score(all_labels, preds, zero_division=0),
        "recall": recall_score(all_labels, preds, zero_division=0),
        "f1": f1_score(all_labels, preds, zero_division=0),
        "threshold": best_threshold,
        "cm": cm,
        "report": report,
        "threshold_stats": threshold_stats,
    }
    
    return metrics


# =============================================================
# AutoGluon Integration
# =============================================================

def train_autogluon_model(train_df: pd.DataFrame, val_df: pd.DataFrame, output_dir: Path):
    """Train AutoGluon MultiModal model."""
    if not AUTOGLUON_AVAILABLE:
        raise ImportError("AutoGluon is required for AutoGluon training")
    
    ensure_dir(output_dir)
    
    print("\n" + "="*60)
    print("🤖 TRAINING AUTOGLUON MULTIMODAL MODEL")
    print("="*60)
    
    # Configure AutoGluon predictor
    predictor = MultiModalPredictor(
        label=CFG.TARGET_COLUMN,  # Use configured target column
        path=str(output_dir),
        problem_type="binary",
        eval_metric="f1",
        verbosity=2,
    )
    
    # Configure hyperparameters for efficiency
    hyperparameters = {
        "model.mmdet_image.checkpoint_name": "yolov3_mobilenetv2_320_300e_coco",
        "optimization.max_epochs": CFG.AUTOGLUON_EPOCHS,
        "optimization.batch_size": CFG.AUTOGLUON_BATCH_SIZE,
        "optimization.learning_rate": 1e-4,
        "model.hf_text.checkpoint_name": "microsoft/DialoGPT-medium",
        "env.num_workers": min(4, _auto_num_workers()),
    }
    
    try:
        # Train the model
        predictor.fit(
            train_data=train_df,
            tuning_data=val_df,
            time_limit=CFG.AUTOGLUON_TIME_LIMIT,
            hyperparameters=hyperparameters,
            save_space=True,
        )
        
        print("✅ AutoGluon model training completed!")
        return predictor
        
    except Exception as e:
        print(f"❌ AutoGluon training failed: {e}")
        return None


def evaluate_autogluon_model(predictor, test_df: pd.DataFrame):
    """Evaluate AutoGluon model and return metrics."""
    if predictor is None:
        return None
    
    print("\n📊 EVALUATING AUTOGLUON MODEL")
    print("="*40)
    
    try:
        # Get predictions
        predictions = predictor.predict(test_df.drop(columns=[CFG.TARGET_COLUMN]))
        probabilities = predictor.predict_proba(test_df.drop(columns=[CFG.TARGET_COLUMN]))
        
        # Convert predictions to appropriate format
        if hasattr(probabilities, 'iloc'):
            probs = probabilities.iloc[:, 1].values  # Positive class probabilities
        else:
            probs = probabilities[:, 1] if probabilities.ndim > 1 else probabilities
        
        labels = test_df[CFG.TARGET_COLUMN].values
        
        # Find best threshold
        best_threshold, threshold_stats = find_best_threshold(labels, probs, "f1")
        
        # Calculate metrics
        preds = (probs >= best_threshold).astype(int)
        report = classification_report(labels, preds, zero_division=0)
        cm = confusion_matrix(labels, preds)
        
        metrics = {
            "acc": accuracy_score(labels, preds),
            "precision": precision_score(labels, preds, zero_division=0),
            "recall": recall_score(labels, preds, zero_division=0),
            "f1": f1_score(labels, preds, zero_division=0),
            "threshold": best_threshold,
            "cm": cm,
            "report": report,
            "threshold_stats": threshold_stats,
        }
        
        return metrics
        
    except Exception as e:
        print(f"❌ AutoGluon evaluation failed: {e}")
        return None


# =============================================================
# Main Training Functions
# =============================================================

def train_pytorch_model():
    """Main training function for PyTorch models (EfficientNet or ViT)."""
    global interrupted
    
    # Set up signal handlers for graceful interruption
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Initialize
    set_seed(CFG.SEED)
    ensure_dir(CFG.CKPT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")
    print(f"📊 Training model: {CFG.MODEL_TYPE.upper()}")
    print(f"📊 Target column: {CFG.TARGET_COLUMN}")
    print(f"📊 Imbalance handling strategy: {CFG.BALANCE_STRATEGY}")

    # Create data loaders
    print("\n" + "="*60)
    print("📂 CREATING DATA LOADERS")
    print("="*60)
    
    train_loader, train_ds = get_loader(
        "train", 
        batch_size=CFG.batch_size, 
        item_material=CFG.ITEM_MATERIAL, 
        fraction=CFG.FRACTION
    )
    val_loader, val_ds = get_loader(
        "validation", 
        batch_size=CFG.batch_size, 
        item_material=CFG.ITEM_MATERIAL, 
        fraction=CFG.FRACTION
    )

    # Print imbalance statistics
    print(f"\n📈 Training set imbalance ratio: {train_ds.class_weights['imbalance_ratio']:.2f}")
    print(f"📈 Validation set imbalance ratio: {val_ds.class_weights['imbalance_ratio']:.2f}")
    
    # Show actual batches per epoch
    print(f"📊 Training batches per epoch: {len(train_loader)}")
    print(f"📊 Validation batches per epoch: {len(val_loader)}")

    # Create model
    print("\n" + "="*60)
    print(f"🤖 CREATING {CFG.MODEL_TYPE.upper()} MODEL")
    print("="*60)
    
    model = create_model(CFG.MODEL_TYPE, pretrained=True).to(device)
    print(f"✅ Model created and moved to {device}")
    
    # Start with frozen backbone for warmup
    freeze_backbone(model, freeze=True)

    # Create optimized loss function based on strategy
    criterion = create_criterion(train_ds, device)

    # Set up optimizers for two-phase training (warmup + fine-tuning)
    head_params = list(model.head.parameters())
    if isinstance(model, EfficientNetDefectModel):
        backbone_params = [p for name, p in model.backbone.named_parameters() if not name.startswith('classifier')]
    else:  # ViTDefectModel
        backbone_params = list(model.backbone.parameters())

    optimizer = optim.AdamW([
        {"params": head_params, "lr": CFG.learning_rate, "name": "head"},
        {"params": backbone_params, "lr": 0.0, "name": "backbone"},  # Start frozen
    ], weight_decay=CFG.WEIGHT_DECAY)
    
    print(f"⚙️  Optimizer configured: head_lr={CFG.learning_rate}, backbone_lr=0.0 (frozen initially)")

    # Set up mixed precision scaler
    if device.type == "cpu":
        scaler = None
    else:
        scaler = torch.cuda.amp.GradScaler() if CFG.USE_AMP else None

    if scaler:
        print("⚡ Mixed precision training enabled")

    # Resume from checkpoint if available
    start_epoch = 0
    best_f1 = -1.0
    
    if CFG.CKPT_LAST.exists():
        try:
            print(f"\n🔄 Loading checkpoint from {CFG.CKPT_LAST}")
            ckpt = torch.load(CFG.CKPT_LAST, map_location=device)
            
            # Check if model type and target column match
            if (ckpt.get("model_type", "efficientnet") == CFG.MODEL_TYPE and 
                ckpt.get("target_column", "defect") == CFG.TARGET_COLUMN):
                model.load_state_dict(ckpt["model_state"])
                
                if "optim_state" in ckpt:
                    optimizer.load_state_dict(ckpt["optim_state"])
                if scaler is not None and "scaler_state" in ckpt:
                    scaler.load_state_dict(ckpt["scaler_state"])
                    
                start_epoch = ckpt.get("epoch", -1) + 1
                best_f1 = ckpt.get("best_f1", best_f1)
                print(f"✅ Resumed from epoch {start_epoch} (best_f1={best_f1:.4f})")
            else:
                print(f"⚠️  Model type or target column mismatch in checkpoint. Starting fresh.")
        except Exception as e:
            print(f"⚠️  Failed to resume from checkpoint: {e}")

    # Training loop
    print("\n" + "="*60)
    print(f"🚀 STARTING TRAINING FOR {CFG.epochs} EPOCHS")
    print("="*60)
    
    try:
        for epoch in range(start_epoch, CFG.epochs):
            if interrupted:
                save_prototype_model(model, optimizer, epoch, best_f1, scaler)
                break
                
            epoch_start = time.time()
            print(f"\n🔄 Epoch {epoch+1}/{CFG.epochs}")

            # Unfreeze backbone after warmup period
            if epoch == CFG.WARMUP_EPOCHS:
                freeze_backbone(model, freeze=False)
                # Update optimizer to include backbone learning rate
                for param_group in optimizer.param_groups:
                    if param_group.get("name") == "backbone":
                        param_group["lr"] = CFG.learning_rate_backbone
                model_name = "EfficientNet" if isinstance(model, EfficientNetDefectModel) else "ViT-DINOv2"
                print(f"🔓 Warmup complete! {model_name} backbone unfrozen with LR={CFG.learning_rate_backbone}")

            # Train for one epoch
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
            
            if interrupted:
                save_prototype_model(model, optimizer, epoch, best_f1, scaler)
                break

            # Validate
            metrics = evaluate(model, val_loader, criterion, device)
            elapsed = time.time() - epoch_start
            
            # Print comprehensive results
            print(f"\n📊 Epoch {epoch+1}/{CFG.epochs} Results ({elapsed:.1f}s):")
            print("-" * 50)
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {metrics['val_loss']:.4f}")
            print(f"Metrics @ threshold {metrics['threshold']:.3f}:")
            print(f"  • Accuracy:  {metrics['acc']:.4f}")
            print(f"  • Precision: {metrics['precision']:.4f}")
            print(f"  • Recall:    {metrics['recall']:.4f}")
            print(f"  • F1-Score:  {metrics['f1']:.4f}")
            
            # Print confusion matrix in a nice format
            cm = metrics["cm"]
            print(f"\nConfusion Matrix:")
            print(f"                Predicted")
            print(f"              Neg    Pos")
            print(f"Actual  Neg  {cm[0,0]:4d}  {cm[0,1]:4d}")
            print(f"        Pos  {cm[1,0]:4d}  {cm[1,1]:4d}")
            
            # Save checkpoints
            payload = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "best_f1": float(max(best_f1, metrics["f1"])),
                "model_type": CFG.MODEL_TYPE,
                "target_column": CFG.TARGET_COLUMN,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in CFG.__dict__.items()},
                "train_class_distribution": train_ds.get_class_distribution(),
                "class_weights": train_ds.class_weights,
            }
            if scaler is not None:
                payload["scaler_state"] = scaler.state_dict()

            # Save last checkpoint
            torch.save(payload, CFG.CKPT_LAST)

            # Save best checkpoint if F1 improved
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                payload_best = {
                    **payload,
                    "best_threshold": float(metrics["threshold"]),
                    "best_metrics": {
                        k: (float(v) if isinstance(v, (int, float, np.number)) else 
                            v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in metrics.items()
                        if k not in {"report"}
                    },
                    "validation_report": metrics["report"],
                }
                torch.save(payload_best, CFG.CKPT_BEST)
                print(f"🏆 NEW BEST MODEL! F1: {best_f1:.4f} → {CFG.CKPT_BEST}")
            
            print(f"💾 Checkpoint saved → {CFG.CKPT_LAST}")

    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user!")
        save_prototype_model(model, optimizer, epoch if 'epoch' in locals() else start_epoch, best_f1, scaler)
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        if 'model' in locals():
            save_prototype_model(model, optimizer, epoch if 'epoch' in locals() else start_epoch, best_f1, scaler)
        raise
    
    print("\n" + "="*60)
    print("🎉 PYTORCH TRAINING COMPLETED!")
    print("="*60)
    
    if CFG.CKPT_BEST.exists():
        print(f"🏆 Best model saved at: {CFG.CKPT_BEST} (F1: {best_f1:.4f})")
    else:
        print("⚠️  No best model was saved during training")
    
    # Final summary
    model_name = CFG.MODEL_TYPE.upper()
    print(f"\n📊 {model_name} TRAINING SUMMARY:")
    print(f"  • Target: {CFG.TARGET_COLUMN}")
    print(f"  • Strategy: {CFG.BALANCE_STRATEGY}")
    if CFG.BALANCE_STRATEGY in ["sampler", "both"]:
        print(f"  • Sampling: {CFG.SAMPLING_STRATEGY} with smoothing {CFG.SAMPLER_SMOOTHING}")
    if CFG.BALANCE_STRATEGY in ["loss_weight", "both"]:
        print(f"  • Loss weighting: pos_weight={train_ds.class_weights['pos_weight']:.3f}")
    print(f"  • Final best F1: {best_f1:.4f}")
    
    return best_f1


def train_autogluon_pipeline():
    """Main function for AutoGluon training pipeline."""
    print("\n" + "="*60)
    print("🤖 AUTOGLUON MULTIMODAL PIPELINE")
    print("="*60)
    
    # Create datasets for AutoGluon
    train_df, train_ds = get_loader("train", item_material=CFG.ITEM_MATERIAL, 
                                   fraction=CFG.FRACTION, for_autogluon=True)
    val_df, val_ds = get_loader("validation", item_material=CFG.ITEM_MATERIAL, 
                               fraction=CFG.FRACTION, for_autogluon=True)
    test_df, test_ds = get_loader("test", item_material=CFG.ITEM_MATERIAL, 
                                 fraction=CFG.FRACTION, for_autogluon=True)
    
    # Train AutoGluon model
    predictor = train_autogluon_model(train_df, val_df, CFG.AUTOGLUON_DIR)
    
    if predictor is not None:
        # Evaluate on test set
        test_metrics = evaluate_autogluon_model(predictor, test_df)
        
        if test_metrics:
            print("\n📊 AUTOGLUON TEST RESULTS:")
            print("-" * 40)
            print(f"Metrics @ threshold {test_metrics['threshold']:.3f}:")
            print(f"  • Accuracy:  {test_metrics['acc']:.4f}")
            print(f"  • Precision: {test_metrics['precision']:.4f}")
            print(f"  • Recall:    {test_metrics['recall']:.4f}")
            print(f"  • F1-Score:  {test_metrics['f1']:.4f}")
            
            # Print confusion matrix
            cm = test_metrics["cm"]
            print(f"\nConfusion Matrix:")
            print(f"                Predicted")
            print(f"              Neg    Pos")
            print(f"Actual  Neg  {cm[0,0]:4d}  {cm[0,1]:4d}")
            print(f"        Pos  {cm[1,0]:4d}  {cm[1,1]:4d}")
            
            # Save metrics
            metrics_path = CFG.AUTOGLUON_DIR / "test_metrics.json"
            import json
            with open(metrics_path, 'w') as f:
                serializable_metrics = {
                    k: (v.tolist() if isinstance(v, np.ndarray) else 
                        float(v) if isinstance(v, (int, float, np.number)) else v)
                    for k, v in test_metrics.items()
                    if k not in {"report"}
                }
                json.dump(serializable_metrics, f, indent=2)
            print(f"💾 Metrics saved → {metrics_path}")
            
            return test_metrics['f1']
        else:
            print("❌ AutoGluon evaluation failed")
            return None
    else:
        print("❌ AutoGluon training failed")
        return None


def run_comparative_study():
    """Run comparative study across all model types."""
    print("\n" + "="*80)
    print("🚀 COMPREHENSIVE DEFECT DETECTION COMPARATIVE STUDY")
    print(f"🎯 Target Column: {CFG.TARGET_COLUMN}")
    print("="*80)
    
    results = {}
    
    # Run EfficientNet
    print(f"\n{'='*20} EFFICIENTNET-B3 {'='*20}")
    CFG.MODEL_TYPE = "efficientnet"
    try:
        efficientnet_f1 = train_pytorch_model()
        results["EfficientNet-B3"] = efficientnet_f1
    except Exception as e:
        print(f"❌ EfficientNet training failed: {e}")
        results["EfficientNet-B3"] = None
    
    # Run ViT if available
    if TRANSFORMERS_AVAILABLE:
        print(f"\n{'='*20} VIT-DINOV2-SMALL {'='*20}")
        CFG.MODEL_TYPE = "vit"
        try:
            vit_f1 = train_pytorch_model()
            results["ViT-DINOv2-Small"] = vit_f1
        except Exception as e:
            print(f"❌ ViT training failed: {e}")
            results["ViT-DINOv2-Small"] = None
    else:
        print(f"\n⚠️  Skipping ViT training - transformers library not available")
        results["ViT-DINOv2-Small"] = None
    
    # Run AutoGluon if available
    if AUTOGLUON_AVAILABLE:
        print(f"\n{'='*20} AUTOGLUON MULTIMODAL {'='*20}")
        try:
            autogluon_f1 = train_autogluon_pipeline()
            results["AutoGluon-MM"] = autogluon_f1
        except Exception as e:
            print(f"❌ AutoGluon training failed: {e}")
            results["AutoGluon-MM"] = None
    else:
        print(f"\n⚠️  Skipping AutoGluon training - autogluon library not available")
        results["AutoGluon-MM"] = None
    
    # Print final comparison
    print("\n" + "="*80)
    print("📊 FINAL COMPARATIVE RESULTS")
    print("="*80)
    
    print(f"\nTarget Column: {CFG.TARGET_COLUMN}")
    print("Model Performance (F1-Score):")
    print("-" * 40)
    for model_name, f1_score in results.items():
        if f1_score is not None:
            print(f"{model_name:20}: {f1_score:.4f}")
        else:
            print(f"{model_name:20}: FAILED")
    
    # Find best model
    valid_results = {k: v for k, v in results.items() if v is not None}
    if valid_results:
        best_model = max(valid_results, key=valid_results.get)
        best_score = valid_results[best_model]
        print(f"\n🏆 BEST MODEL: {best_model} (F1: {best_score:.4f})")
    else:
        print("\n❌ No models completed successfully")
    
    return results


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(description="Enhanced Defect Detection Training Pipeline")
    parser.add_argument("--model", type=str, default="efficientnet", 
                       choices=["efficientnet", "vit", "autogluon", "all"],
                       help="Model type to train")
    parser.add_argument("--material", type=str, default="cardboard",
                       help="Material filter (or 'all' for no filter)")
    parser.add_argument("--target", type=str, default="major_defect",
                       help="Target column name (default: major_defect)")
    parser.add_argument("--epochs", type=int, default=None,
                       help="Number of epochs (overrides model-specific defaults)")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Batch size (overrides model-specific defaults)")
    parser.add_argument("--fraction", type=float, default=1.0,
                       help="Fraction of data to use")
    parser.add_argument("--balance-strategy", type=str, default="both",
                       choices=["none", "loss_weight", "sampler", "both"],
                       help="Imbalance handling strategy")
    parser.add_argument("--sampling-strategy", type=str, default="oversample",
                       choices=["oversample", "undersample"],
                       help="Sampling strategy when using sampler")
    parser.add_argument("--pos-weight-factor", type=float, default=2.0,
                       help="Factor to multiply pos_weight for loss weighting")
    
    args = parser.parse_args()
    
    # Update configuration
    CFG.MODEL_TYPE = args.model
    CFG.ITEM_MATERIAL = args.material
    CFG.TARGET_COLUMN = args.target
    CFG.FRACTION = args.fraction
    CFG.BALANCE_STRATEGY = args.balance_strategy
    CFG.SAMPLING_STRATEGY = args.sampling_strategy
    CFG.POS_WEIGHT_FACTOR = args.pos_weight_factor
    
    # Override epochs and batch size if specified
    if args.epochs is not None:
        CFG.EFFICIENTNET_EPOCHS = args.epochs
        CFG.VIT_EPOCHS = args.epochs
        CFG.AUTOGLUON_EPOCHS = min(args.epochs, 20)  # Cap AutoGluon epochs
    
    if args.batch_size is not None:
        CFG.EFFICIENTNET_BATCH_SIZE = args.batch_size
        CFG.VIT_BATCH_SIZE = min(args.batch_size, 16)  # Cap ViT batch size due to memory
        CFG.AUTOGLUON_BATCH_SIZE = args.batch_size
    
    # Update checkpoint paths to include model type and target
    model_dir = f"{CFG.MODEL_TYPE}_{CFG.TARGET_COLUMN}"
    CFG.CKPT_DIR = Path("checkpoints") / model_dir
    CFG.CKPT_LAST = CFG.CKPT_DIR / "last.pth"
    CFG.CKPT_BEST = CFG.CKPT_DIR / "best.pth"
    CFG.CKPT_PROTOTYPE = CFG.CKPT_DIR / "prototype.pth"
    CFG.AUTOGLUON_DIR = Path("autogluon_models") / f"{CFG.ITEM_MATERIAL}_{CFG.TARGET_COLUMN}"
    
    print(f"🔧 Configuration:")
    print(f"   Model: {CFG.MODEL_TYPE}")
    print(f"   Target Column: {CFG.TARGET_COLUMN}")
    print(f"   Material: {CFG.ITEM_MATERIAL}")
    print(f"   Epochs: {CFG.epochs}")
    print(f"   Batch Size: {CFG.batch_size}")
    print(f"   Image Size: {CFG.image_size}")
    print(f"   Data Fraction: {CFG.FRACTION}")
    print(f"   Balance Strategy: {CFG.BALANCE_STRATEGY}")
    if CFG.BALANCE_STRATEGY in ["sampler", "both"]:
        print(f"   Sampling Strategy: {CFG.SAMPLING_STRATEGY}")
    if CFG.BALANCE_STRATEGY in ["loss_weight", "both"]:
        print(f"   Pos Weight Factor: {CFG.POS_WEIGHT_FACTOR}")
    
    # Show checkpoint and output directories
    print(f"\n📁 Directories:")
    print(f"   Checkpoints: {CFG.CKPT_DIR}")
    print(f"   AutoGluon: {CFG.AUTOGLUON_DIR}")
    
    # Run training based on model selection
    if args.model == "all":
        run_comparative_study()
    elif args.model in ["efficientnet", "vit"]:
        train_pytorch_model()
    elif args.model == "autogluon":
        train_autogluon_pipeline()
    else:
        raise ValueError(f"Unknown model type: {args.model}")


# =============================================================
# Imbalance Analysis Helper
# =============================================================

def analyze_imbalance():
    """Analyze class imbalance across different materials and splits."""
    print("\n" + "="*60)
    print("📊 CLASS IMBALANCE ANALYSIS")
    print("="*60)
    
    splits = ["train", "validation", "test"]
    materials = ["cardboard", "glass", "metal", "paper", "plastic"]
    
    analysis_results = {}
    
    for split in splits:
        print(f"\n{split.upper()} Split Analysis:")
        print("-" * 40)
        
        parquet_path = CFG.DATASET_DIR / f"query-{split}.parquet"
        if not parquet_path.exists():
            print(f"⚠️  {parquet_path} not found, skipping...")
            continue
            
        df = pd.read_parquet(parquet_path)
        
        # Overall distribution
        if CFG.TARGET_COLUMN in df.columns:
            total_pos = (df[CFG.TARGET_COLUMN] == 1).sum()
            total_neg = (df[CFG.TARGET_COLUMN] == 0).sum()
            total_ratio = total_neg / max(1, total_pos)
            
            print(f"Overall: pos={total_pos}, neg={total_neg}, ratio={total_ratio:.2f}:1")
            analysis_results[f"{split}_overall"] = {
                "pos": int(total_pos),
                "neg": int(total_neg), 
                "ratio": float(total_ratio)
            }
            
            # By material
            for material in materials:
                material_df = df[df["item_material"] == material]
                if len(material_df) > 0:
                    mat_pos = (material_df[CFG.TARGET_COLUMN] == 1).sum()
                    mat_neg = (material_df[CFG.TARGET_COLUMN] == 0).sum()
                    mat_ratio = mat_neg / max(1, mat_pos)
                    
                    print(f"{material:10}: pos={mat_pos:4d}, neg={mat_neg:5d}, ratio={mat_ratio:6.2f}:1")
                    analysis_results[f"{split}_{material}"] = {
                        "pos": int(mat_pos),
                        "neg": int(mat_neg),
                        "ratio": float(mat_ratio)
                    }
        else:
            print(f"⚠️  Column '{CFG.TARGET_COLUMN}' not found in {split} data")
    
    return analysis_results


# =============================================================
# Entry Point
# =============================================================
if __name__ == "__main__":
    # Add option to run imbalance analysis
    if len(sys.argv) > 1 and sys.argv[1] == "--analyze":
        analyze_imbalance()
    else:
        main()