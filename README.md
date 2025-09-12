# DevIgnite-AI Defect Detection

An AI-powered defect detection system leveraging YOLO models for automated visual inspection. This project provides tools for training, evaluating, and deploying deep learning models to identify defects in images, suitable for industrial and manufacturing applications.

## Features

- Train and evaluate YOLO-based models for defect detection
- Pre-trained weights and custom training support
- Inference pipeline for real-time or batch processing
- Visualizations: confusion matrix, precision-recall curves, batch predictions
- Modular codebase for easy extension

## Project Structure

```
DevIgnite-AI_DefectDetection/
├── defect_detection/
│   ├── defect_detection_train.py   # Training script
│   ├── yolo11n.pt, yolov8n.pt     # Pre-trained YOLO weights
│   └── runs/train/train/          # Training outputs (plots, weights, logs)
│       └── weights/               # Best and last model checkpoints
├── pipeline/
│   ├── app.py                     # Inference API or script
│   ├── models/defect_dt.pt        # Deployed model weights
│   └── requirements.txt           # Pipeline dependencies
├── requirements.txt               # Project dependencies
└── README.md                      # Project documentation
```

## Installation

1. Clone the repository:
   ```powershell
   git clone <repo-url>
   cd DevIgnite-AI_DefectDetection
   ```
2. Install Python dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
   For pipeline-specific dependencies:
   ```powershell
   pip install -r pipeline/requirements.txt
   ```

## Usage

### Training

- Edit `defect_detection/defect_detection_train.py` to configure your dataset and parameters.
- Run the training script:
  ```powershell
  python defect_detection/defect_detection_train.py
  ```
- Training outputs (plots, weights, logs) will be saved in `defect_detection/runs/train/train/`.

### Inference

- Place your trained model (e.g., `best.pt`) in `pipeline/models/` as `defect_dt.pt`.
- Run the inference script or API:
  ```powershell
  python pipeline/app.py
  ```
- Adjust `app.py` as needed for your input/output requirements.

## Requirements

- Python 3.8+
- See `requirements.txt` and `pipeline/requirements.txt` for all dependencies
- Recommended: CUDA-enabled GPU for training

## Results

- Training metrics and visualizations are saved in `defect_detection/runs/train/train/`:
  - `confusion_matrix.png`, `results.png`, precision-recall curves, etc.
- Model checkpoints: `best.pt`, `last.pt`, `best.onnx`

## Contributing

Contributions are welcome! Please open issues or submit pull requests for improvements.

## Contact

For questions or support, please contact the project maintainer
.
