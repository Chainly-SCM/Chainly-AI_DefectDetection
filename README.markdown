# Defect Detection Model Training

## Overview
This Python script trains a deep learning model for detecting defects in images, specifically for a given material (e.g., cardboard). The model uses a **ResNet50** backbone with a custom classification head to predict whether an image contains a defect (binary classification). The code is built to handle imbalanced datasets, optimize model performance, and save checkpoints for resuming training or inference. **Note**: This is a work-in-progress, with ongoing efforts to address issues related to class imbalance and improving accuracy.

## Key Components

### 1. Configuration (`Config` Class)
- Defines hyperparameters and paths, such as:
  - Dataset paths for images and metadata (parquet files).
  - Training settings: batch size, epochs, learning rates, etc.
  - Imbalance handling strategy: options include loss weighting or oversampling.
  - Mixed precision training and image size configuration.

### 2. Utilities
- Functions for reproducibility (`set_seed`) and directory creation (`ensure_dir`).
- Determines the number of workers for data loading based on CPU cores.

### 3. Dataset (`SCMDataset` Class)
- Loads image data and metadata from parquet files.
- Supports material filtering (e.g., only cardboard images).
- Handles balanced subsampling when using a fraction of the data (`FRACTION < 1.0`).
- Applies data augmentations (e.g., random crops, flips, rotations) for training and standard preprocessing for validation/test.

### 4. Data Loaders
- Creates `DataLoader` instances for training, validation, and test sets.
- Supports weighted sampling to handle class imbalance during training.
- Uses different augmentations for training vs. validation/test to improve generalization.

### 5. Model (`ResNetDefectModel` Class)
- Uses a pre-trained **ResNet50** as the backbone, with a custom head for binary classification.
- Includes batch normalization, ReLU activations, and dropout for regularization.
- Supports freezing the backbone during a warmup phase for stable training.

### 6. Threshold Search
- Finds the optimal classification threshold to maximize the F1 score on the validation set.
- Computes metrics like accuracy, precision, recall, and confusion matrix.

### 7. Training & Evaluation
#### Training Loop:
- Trains the model with AdamW optimizer and `BCEWithLogitsLoss`.
- Supports mixed precision training for efficiency (if CUDA is available).
- Freezes the backbone for initial epochs (warmup) and unfreezes it for fine-tuning.

#### Evaluation:
- Computes validation metrics (loss, accuracy, precision, recall, F1).
- Saves both the latest and best (based on F1 score) model checkpoints.

### 8. Main Workflow
- Sets random seeds for reproducibility.
- Initializes data loaders, model, loss function, and optimizer.
- Resumes training from a checkpoint if available.
- Runs the training loop, saving checkpoints and printing metrics per epoch.

## Current Status
This is **not the final version** of the code. It is actively being developed and improved to address the following challenges:
- **Class Imbalance**: The dataset may have significantly more non-defective samples than defective ones. The code experiments with:
  - **Loss Weighting**: Adjusts the loss function to prioritize the minority class.
  - **Weighted Sampling**: Oversamples the minority class to balance training.
- **Accuracy Improvements**: Efforts are ongoing to enhance model performance by:
  - Tuning hyperparameters (e.g., learning rates, warmup epochs, sampler exponent).
  - Exploring stronger data augmentations or alternative architectures.
  - Optimizing the threshold search for better F1 scores.

## Usage
1. Ensure dependencies (`torch`, `torchvision`, `pandas`, `numpy`, `Pillow`, `tqdm`, `scikit-learn`) are installed:
   ```bash
   pip install torch torchvision pandas numpy Pillow tqdm scikit-learn
   ```
2. Prepare the dataset:
   - Place images in the directory specified by `CFG.IMAGE_BASE`.
   - Ensure parquet files (`query-train.parquet`, `query-validation.parquet`, `query-test.parquet`) are in `CFG.DATASET_DIR`.
3. Run the script:
   ```bash
   python train.py
   ```
4. Checkpoints will be saved in `CFG.CKPT_DIR`:
   - `last.pth`: Latest model state.
   - `best.pth`: Best model state (by F1 score).

## Notes
- The code assumes CUDA availability for GPU acceleration; it falls back to CPU if no GPU is available.
- The material filter (`CFG.ITEM_MATERIAL`) can be set to `"all"` to include all materials or a specific material like `"cardboard"`.
- Future improvements may include additional imbalance handling techniques, hyperparameter tuning, or alternative models to boost accuracy.