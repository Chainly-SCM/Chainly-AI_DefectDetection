<div>
  <img src="./assets/DevIgnite.png" width="150" align="left" />
  <img src="./assets/Victories4.png" width="150" align="right" />
</div>
<br>
<h1 align="center">Chainly - Defect Detection</h1>

A comprehensive AI-powered defect detection system that combines YOLO-based computer vision with QR/Barcode identification for automated quality control in manufacturing and industrial applications. The system provides both training capabilities and a production-ready API for real-time defect detection and product tracking.

## 🚀 Key Features

### Core Functionality
- Defect-First Pipeline: Detects defects first, then identifies QR codes/barcodes in defective areas
- Real-time Processing: WebSocket-based real-time video processing with live annotations
- Batch Processing: Upload and process video files with background processing
- Multi-format Support: Handles QR codes, barcodes, and various video formats
- Confidence-based Filtering: Only processes high-confidence detections (≥0.5)
- Session Management: Track multiple processing sessions with unique IDs

### Training & Model Management
- YOLO Model Training: Custom training with YOLOv8 support
- Model Export: Automatic ONNX export for production deployment
- Checkpoint Management: Save and resume training with automatic best model selection
- Comprehensive Metrics: Precision, recall, mAP tracking with visualizations

### API & Integration
- FastAPI Backend: RESTful API with WebSocket support
- Azure Deployment: Automated deployment with GitHub Actions
- CSV Export: Structured data export for analysis and reporting
- Video Output: Annotated video generation with defect highlighting


## 📁 Project Structure
```
DevIgnite-AI_DefectDetection/
├── defect_detection/                   # Training Module
│   ├── defect_detection_train.py       # Main training script with custom classes
│   ├── yolo11n.pt                      # YOLO11 nano pre-trained weights
│   ├── yolov8n.pt                      # YOLOv8 nano pre-trained weights
│   └── runs/train/train/               # Training outputs
│       ├── args.yaml                   # Training configuration
│       ├── results.png                 # Training results visualization
│       ├── results.xlsx                # Training metrics in Excel format
│       ├── confusion_matrix.png        # Confusion matrix visualization
│       ├── confusion_matrix_normalized.png # Normalized confusion matrix
│       ├── BoxF1_curve.png            # F1 score curve
│       ├── BoxP_curve.png             # Precision curve
│       ├── BoxPR_curve.png            # Precision-Recall curve
│       ├── BoxR_curve.png             # Recall curve
│       ├── labels.jpg                  # Training labels visualization
│       ├── train_batch*.jpg            # Training batch visualizations
│       ├── val_batch*_labels.jpg       # Validation labels
│       ├── val_batch*_pred.jpg         # Validation predictions
│       └── weights/                    # Model checkpoints
│           ├── best.pt                 # Best performing model
│           ├── last.pt                 # Latest epoch model
│           └── best.onnx               # ONNX export for deployment
├── pipeline/                           # Production Module
│   ├── app.py                          # FastAPI application (1158 lines)
│   ├── WS_TRY.py                       # WebSocket client for real-time testing
│   ├── requirements.docx               # Production requirements documentation
│   ├── models/
│   │   └── defect_dt.pt                # Deployed model weights
│   └── tests/                          # Test Suite
│       ├── __pycache__/                # Python cache files
│       ├── unit_test.py                # Unit tests for core functions
│       ├── integration_test.py         # Integration tests for API endpoints
│       ├── locustfile.py               # Load testing with Locust for performance test
│       └── test_vid.mp4                # Test video file for testing
├── assets/                             # Assets for styling the readme file
│   ├── DevIgnite.png                   # Team Logo
│   ├── Victories4.png                  # Victories 4 Logo
│   └── CV.gif                          # Cloud Architecture Diagram
├── requirements.txt                    # Project dependencies
└── README.md                           # This documentation
```
## 🔧 Configuration

### Training Configuration
The training system uses a modular configuration approach:
```
class Config:
    def __init__(self):
        self.model_name = "yolov8n.pt"      # Pre-trained model
        self.epochs = 50                    # Training epochs
        self.batch_size = 16                # Batch size
        self.img_size = 640                 # Input image size
        self.yaml_path = "data/data.yaml"   # Dataset config
        self.device = "0"                   # GPU device
        self.output_dir = "runs/train"      # Output directory
        self.resume = False                 # Resume training
        self.onnx_opset = 12                # ONNX export version
```

### API Configuration
```
Key configuration in pipeline/app.py:
DEFECT_MODEL_PATH = "models/defect_dt.pt"    # Model path
VIDEO_RESULTS_FOLDER = "video_results"       # Output folder
CSV_PATH = "defect_detection_results.csv"    # Results CSV
```

## 📊 Training Results

Based on the included training results (results.csv), the model achieved:

- Final mAP50: 89.65% (excellent detection accuracy)
- Final mAP50-95: 78.96% (strong overall performance)
- Precision: 85.95% (low false positive rate)
- Recall: 84.14% (good defect detection coverage)
- Training Time: ~10 minutes for 50 epochs

### Performance Metrics by Epoch
| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| 10    | 67.63%    | 65.91% | 75.09%| 53.97%   |
| 25    | 78.36%    | 72.84% | 82.47%| 67.44%   |
| 40    | 84.42%    | 80.06% | 87.15%| 74.57%   |
| 50    | 85.95%    | 84.14% | 89.65%| 78.96%   |

## 🚀 Deployment

### Azure Deployment
The project includes automated deployment via GitHub Actions:

1. Push to main branch triggers deployment
2. Azure VM restart via GitHub Actions
3. Startup Script Runs
4. Production API runs on Azure VM

### Cloud Architecture Diagram
![Demo](./assets/CV.gif) 

##  API Endpoints

##### Health Check
```
GET /health
```

##### Process Video File
```
POST /process-defect-video/
Content-Type: multipart/form-data
```

##### Upload video file (max 200MB)
###### Supported formats: .mp4, .avi, .mov, .mkv, .wmv, .flv, .webm, .m4v

##### Check Processing Status
```
GET /processing-status/{session_id}
```

##### Download Processed Video
```
GET /download-video/{session_id}
```

##### Get Session Details
```
GET /session-details/{session_id}
```

##### Download Results CSV
```
GET /download-csv/{session_id}
```

## 📝 API Documentation

### Request/Response Examples

#### Process Video
```
curl -X POST "http://localhost:8000/process-defect-video/" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_video.mp4"
```
```
Response:
{
    "session_id": "a1b2c3d4",
    "status": "queued",
    "message": "Defect-first video processing started..."
}
```

#### Get Processing Status
```
curl "http://localhost:8000/processing-status/a1b2c3d4"
```
```
Response:
{
    "status": "completed",
    "progress": 100,
    "current_stage": "completed",
    "total_defect_detections": 45,
    "total_qr_found": 12,
    "unique_qr_saved": 8,
    "output_video_path": "video_results/a1b2c3d4_defect_annotated.mp4"
}
```

## 🛠️ Installation

### Prerequisites
- Python 3.10+

### Local Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/ieee-victoris-4-0/DevIgnite-AI_DefectDetection.git
   cd DevIgnite-AI_DemandForeCasting
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   cd pipeline
   python app.py
   ```
   
<div>
  <img src="./assets/DevIgnite.png" width="150" align="left" />
  <img src="./assets/Victories4.png" width="150" align="right" />
</div>

