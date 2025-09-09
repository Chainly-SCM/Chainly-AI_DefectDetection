import os
import io
import uuid
import torch
import pandas as pd
import cv2
import numpy as np
from datetime import datetime
import tempfile
import shutil
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse ,FileResponse
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Any, Tuple
from groundingdino.util.slconfig import SLConfig
from groundingdino.models import build_model
from groundingdino.util.utils import clean_state_dict
from groundingdino.util.inference import predict, load_image
from torchvision import models
import torch.nn as nn

app = FastAPI(title="Box Detection & Defect Classification API")

# Configuration
CONFIG_PATH = "GroundingDINO_SwinT_OGC.py"
WEIGHTS_PATH = "groundingdino_swint_ogc.pth"
DEFECT_MODEL_PATH = "best.pth"
FULL_IMAGES_FOLDER = "full_images"
CROPS_FOLDER = "crops"
ANNOTATED_FOLDER = "annotated"
VIDEO_FRAMES_FOLDER = "video_frames"
VIDEO_RESULTS_FOLDER = "video_results"
CSV_PATH = "detection_results.csv"

# Create directories
for folder in [FULL_IMAGES_FOLDER, CROPS_FOLDER, ANNOTATED_FOLDER, VIDEO_FRAMES_FOLDER, VIDEO_RESULTS_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

class EfficientNetDefectModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b3(weights=None)
        in_feats = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(in_feats, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
    
    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)

def load_grounding_dino():
    """Load GroundingDINO model"""
    args = SLConfig.fromfile(CONFIG_PATH)
    model = build_model(args)
    checkpoint = torch.load(WEIGHTS_PATH, map_location=device, weights_only=False)
    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    model.to(device).eval()
    print("GroundingDINO model loaded successfully")
    return model

def load_defect_model():
    """Load defect detection model"""
    try:
        checkpoint = torch.load(DEFECT_MODEL_PATH, map_location=device, weights_only=False)
    except Exception:
        try:
            torch.serialization.add_safe_globals([np.core.multiarray._reconstruct])
            checkpoint = torch.load(DEFECT_MODEL_PATH, map_location=device, weights_only=True)
        except Exception:
            checkpoint = torch.load(DEFECT_MODEL_PATH, map_location=device, weights_only=False)
    
    model = EfficientNetDefectModel()
    
    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    elif "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device).eval()
    print("Defect detection model loaded successfully")
    return model

# Load models
grounding_dino_model = load_grounding_dino()
defect_model = load_defect_model()

def preprocess_image(file_data: bytes) -> np.ndarray:
    """Convert uploaded file to numpy array"""
    image_stream = io.BytesIO(file_data)
    img = Image.open(image_stream)
    img.verify()
    
    image_stream.seek(0)
    img = Image.open(image_stream)
    img_rgb = img.convert("RGB")
    img_array = np.array(img_rgb)
    
    if len(img_array.shape) != 3 or img_array.shape[2] != 3:
        raise ValueError(f"Invalid image shape: {img_array.shape}")
    
    return img_array

def get_highest_confidence_detection(boxes: torch.Tensor, logits: torch.Tensor, 
                                   phrases: List[str]) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """
    Keep only the detection with the highest confidence score
    """
    if len(boxes) == 0:
        return boxes, logits, phrases
    
    # Find the index with highest confidence
    highest_conf_idx = torch.argmax(logits).item()
    
    # Keep only the highest confidence detection
    best_box = boxes[highest_conf_idx:highest_conf_idx+1]
    best_logit = logits[highest_conf_idx:highest_conf_idx+1]
    best_phrase = [phrases[highest_conf_idx]]
    
    print(f"Selected highest confidence detection: {best_phrase[0]} with confidence {best_logit[0]:.3f}")
    print(f"Filtered from {len(boxes)} to 1 detection")
    
    return best_box, best_logit, best_phrase

def detect_boxes(image: np.ndarray) -> tuple:
    """Detect boxes using GroundingDINO with single label per object"""
    import tempfile
    
    # Create temp file without auto-delete to handle Windows file locking
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
        temp_path = tmp_file.name
    
    try:
        # Convert RGB to BGR for OpenCV saving
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(temp_path, image_bgr)
        
        # Load image using the same method as your working code
        image_source, processed_image = load_image(temp_path)
        
        # Predict with multiple box types
        boxes, logits, phrases = predict(
            model=grounding_dino_model,
            image=processed_image,
            caption="cardboard box, plastic box, paper box, carton box, box",
            box_threshold=0.35,  # Lowered threshold to catch more detections
            text_threshold=0.20,  # Lowered threshold
            device=device
        )
        
        print(f"Raw detections: {len(boxes)} boxes with phrases: {phrases}")
        
        if len(boxes) > 0:
            # Keep only the highest confidence detection
            boxes, logits, phrases = get_highest_confidence_detection(
                boxes, logits, phrases
            )
            
            print(f"After filtering: {len(boxes)} box with phrase: {phrases}")
        
        return boxes, logits, phrases
        
    finally:
        # Clean up temp file - use try/except for Windows compatibility
        try:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        except (OSError, PermissionError) as e:
            print(f"Warning: Could not delete temp file {temp_path}: {e}")
            # Try again after a small delay
            import time
            time.sleep(0.1)
            try:
                os.unlink(temp_path)
            except:
                pass  # If still can't delete, just continue

def crop_boxes_from_image(image_source: np.ndarray, boxes: torch.Tensor) -> List[np.ndarray]:
    """Extract crops from detected boxes"""
    if len(boxes) == 0:
        return []
    
    h, w, _ = image_source.shape
    boxes = boxes * torch.Tensor([w, h, w, h]).to(boxes.device)
    
    xyxy = torch.zeros_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2]/2  # x1
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3]/2  # y1
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2]/2  # x2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3]/2  # y2
    
    xyxy[:, 0] = torch.clamp(xyxy[:, 0], 0, w-1)
    xyxy[:, 1] = torch.clamp(xyxy[:, 1], 0, h-1)
    xyxy[:, 2] = torch.clamp(xyxy[:, 2], 0, w-1)
    xyxy[:, 3] = torch.clamp(xyxy[:, 3], 0, h-1)
    
    xyxy = xyxy.int().cpu().numpy()
    
    crops = []
    for x1, y1, x2, y2 in xyxy:
        if x2 > x1 and y2 > y1:
            crop = image_source[y1:y2, x1:x2]
            if crop.shape[0] > 0 and crop.shape[1] > 0:
                crops.append(crop)
    
    return crops


def create_annotated_video(frames_results: List[Dict[str, Any]], original_video_path: str, 
                          session_id: str, fps: int = 30) -> str:
    """
    Create annotated video from processed frames
    Args:
        frames_results: List of frame processing results
        original_video_path: Path to original video file
        session_id: Session ID for output filename
        fps: Output video FPS
    Returns:
        Path to annotated video file
    """
    if not frames_results:
        raise ValueError("No frames to process")
    
    # Output video path
    output_video_path = os.path.join(VIDEO_RESULTS_FOLDER, f"{session_id}_annotated_video.mp4")
    
    # Get video info from original
    cap = cv2.VideoCapture(original_video_path)
    original_fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Original video: {width}x{height}, {original_fps} FPS, {total_frames} frames")
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video writer for {output_video_path}")
    
    # Create lookup for annotated frames by frame number
    annotated_frames = {}
    for result in frames_results:
        frame_num = result['frame_number']
        # Load annotated frame
        annotated_path = result['annotated_path']
        if os.path.exists(annotated_path):
            annotated_img = cv2.imread(annotated_path)
            if annotated_img is not None:
                # Resize to match video dimensions if needed
                if annotated_img.shape[:2] != (height, width):
                    annotated_img = cv2.resize(annotated_img, (width, height))
                annotated_frames[frame_num] = annotated_img
    
    print(f"Loaded {len(annotated_frames)} annotated frames")
    
    # Process all frames
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to beginning
    current_frame = 0
    frames_written = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Use annotated frame if available, otherwise original frame
        if current_frame in annotated_frames:
            output_frame = annotated_frames[current_frame]
            print(f"Using annotated frame {current_frame}")
        else:
            output_frame = frame
        
        # Write frame to output video
        out.write(output_frame)
        frames_written += 1
        
        if frames_written % 100 == 0:
            print(f"Written {frames_written}/{total_frames} frames...")
        
        current_frame += 1
    
    # Clean up
    cap.release()
    out.release()
    
    print(f"Annotated video saved to: {output_video_path}")
    print(f"Total frames written: {frames_written}")
    
    return output_video_path


def read_qr_code(image: np.ndarray) -> str:
    """Read QR code from image, return random UUID if not found"""
    try:
        detector = cv2.QRCodeDetector()
        data, _, _ = detector.detectAndDecode(image)
        if data and data.strip():
            return data.strip()
        else:
            # Generate random QR code if not found
            return f"QR_{str(uuid.uuid4())[:8]}"
    except Exception as e:
        print(f"Error reading QR code: {e}")
        return f"QR_{str(uuid.uuid4())[:8]}"

def classify_defect(crop: np.ndarray) -> Tuple[str, float]:
    """Classify crop as defective or not defective, return label and confidence"""
    try:
        if crop.shape[0] == 0 or crop.shape[1] == 0:
            return "unknown", 0.0
        
        img = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
        
        tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        
        with torch.no_grad():
            pred = defect_model(tensor)
            if pred.shape[1] == 2:
                # Multi-class output
                probabilities = torch.softmax(pred, dim=1)
                predicted_class = pred.argmax(dim=1).item()
                confidence = probabilities[0, predicted_class].item()
                label = "defective" if predicted_class == 1 else "not defective"
            else:
                # Binary output
                sigmoid_output = torch.sigmoid(pred).item()
                confidence = max(sigmoid_output, 1 - sigmoid_output)  # Get confidence as max probability
                label = "defective" if sigmoid_output > 0.5 else "not defective"
        
        return label, confidence
    except Exception as e:
        print(f"Error in defect classification: {e}")
        return "unknown", 0.0

def custom_annotate(image_source: np.ndarray, boxes: torch.Tensor, logits: torch.Tensor, 
                   phrases: List[str], defect_results: List[Tuple[str, float]]) -> np.ndarray:
    """
    Custom annotation function that combines class labels and defect detection results
    """
    # Convert numpy array to PIL Image
    if isinstance(image_source, np.ndarray):
        if image_source.dtype != np.uint8:
            image_source = (image_source * 255).astype(np.uint8)
        pil_img = Image.fromarray(image_source)
    else:
        pil_img = image_source
    
    draw = ImageDraw.Draw(pil_img)
    
    # Try to load a font, fallback to default if not available
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", 20)
            small_font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()
            small_font = ImageFont.load_default()
    
    H, W = pil_img.size[1], pil_img.size[0]  # PIL returns (width, height)
    
    for i, (box, logit, phrase) in enumerate(zip(boxes, logits, phrases)):
        # Convert normalized coordinates to pixel coordinates
        box = box * torch.tensor([W, H, W, H])
        box[:2] -= box[2:] / 2  # Convert center to top-left
        box[2:] += box[:2]      # Convert width/height to bottom-right
        
        x1, y1, x2, y2 = box.int().tolist()
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        
        # Get defect result for this box
        defect_label, defect_conf = defect_results[i] if i < len(defect_results) else ("unknown", 0.0)
        
        # Choose colors based on defect status
        if defect_label == "defective":
            box_color = (255, 0, 0)      # Red for defective
            text_bg_color = (255, 0, 0, 180)  # Semi-transparent red
        elif defect_label == "not defective":
            box_color = (0, 255, 0)      # Green for not defective  
            text_bg_color = (0, 255, 0, 180)  # Semi-transparent green
        else:
            box_color = (255, 255, 0)    # Yellow for unknown
            text_bg_color = (255, 255, 0, 180)  # Semi-transparent yellow
        
        # Draw bounding box
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)
        
        # Create combined label with class, detection confidence, defect status and defect confidence
        detection_conf = float(logit)
        combined_label = f"{phrase} ({detection_conf:.2f})\n{defect_label} ({defect_conf:.2f})"
        
        # Calculate text size for background rectangle
        lines = combined_label.split('\n')
        line_heights = []
        line_widths = []
        
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_widths.append(bbox[2] - bbox[0])
            line_heights.append(bbox[3] - bbox[1])
        
        text_width = max(line_widths)
        text_height = sum(line_heights) + 5 * (len(lines) - 1)  # 5px spacing between lines
        
        # Position text box (above the detection box if possible, otherwise inside)
        text_x = x1
        text_y = max(0, y1 - text_height - 10) if y1 - text_height - 10 > 0 else y1 + 5
        
        # Create a semi-transparent background for better text visibility
        overlay = Image.new('RGBA', pil_img.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        
        # Draw background rectangle
        overlay_draw.rectangle(
            [text_x - 5, text_y - 5, text_x + text_width + 5, text_y + text_height + 5],
            fill=text_bg_color
        )
        
        # Composite overlay with main image
        pil_img = Image.alpha_composite(pil_img.convert('RGBA'), overlay).convert('RGB')
        draw = ImageDraw.Draw(pil_img)
        
        # Draw text lines
        current_y = text_y
        for i, line in enumerate(lines):
            # Use different fonts for different lines if needed
            current_font = font if i == 0 else small_font
            draw.text((text_x, current_y), line, fill=(255, 255, 255), font=current_font)
            current_y += line_heights[i] + 5
    
    # Convert back to numpy array
    return np.array(pil_img)

def save_image_bgr(path: str, image: np.ndarray):
    """Save RGB image as BGR for OpenCV"""
    cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

def extract_frames_from_video(video_path: str, frame_skip: int = 30) -> List[Tuple[np.ndarray, int]]:
    """
    Extract frames from video file
    Args:
        video_path: Path to video file
        frame_skip: Process every Nth frame (default 30 = ~1 fps for 30fps video)
    Returns:
        List of tuples (frame_array, frame_number)
    """
    frames = []
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Video info: {total_frames} frames, {fps} FPS")
    print(f"Processing every {frame_skip} frames")
    
    frame_number = 0
    processed_frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process every frame_skip frames
        if frame_number % frame_skip == 0:
            # Convert BGR to RGB for consistency
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((frame_rgb, frame_number))
            processed_frames += 1
            
            if processed_frames % 10 == 0:
                print(f"Extracted {processed_frames} frames...")
        
        frame_number += 1
    
    cap.release()
    print(f"Extracted {len(frames)} frames from {total_frames} total frames")
    return frames

def process_video_frame(frame: np.ndarray, frame_number: int, session_id: str) -> Dict[str, Any]:
    """
    Process a single video frame for box detection
    Returns result dict if box detected, None otherwise
    """
    try:
        # Detect boxes in frame
        boxes, logits, phrases = detect_boxes(frame)
        
        if len(boxes) == 0:
            return None  # No boxes detected, skip this frame
        
        # Extract crop first to get defect classification
        crops = crop_boxes_from_image(frame, boxes)
        
        if len(crops) == 0:
            return None  # No valid crops, skip this frame
        
        crop = crops[0]  # We only process the highest confidence detection
        
        # Classify defect
        defect_label, defect_confidence = classify_defect(crop)
        
        # Create annotated frame with custom annotation
        annotated_frame = custom_annotate(
            image_source=frame, 
            boxes=boxes, 
            logits=logits, 
            phrases=phrases,
            defect_results=[(defect_label, defect_confidence)]
        )
        
        # Read QR code
        qr_id = read_qr_code(crop)
        
        # Generate file paths
        frame_path = os.path.join(VIDEO_FRAMES_FOLDER, f"{session_id}_frame_{frame_number:06d}.jpg")
        crop_path = os.path.join(CROPS_FOLDER, f"{session_id}_frame_{frame_number:06d}_crop.jpg")
        annotated_path = os.path.join(ANNOTATED_FOLDER, f"{session_id}_frame_{frame_number:06d}_annotated.jpg")
        
        # Save images
        save_image_bgr(frame_path, frame)
        save_image_bgr(crop_path, crop)
        save_image_bgr(annotated_path, annotated_frame)
        
        # Get detection info
        detection_phrase = phrases[0] if len(phrases) > 0 else "box"
        confidence = float(logits[0]) if len(logits) > 0 else 0.0
        
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        result = {
            "id": qr_id,
            "full_image_path": frame_path,
            "crop_path": crop_path,
            "annotated_path": annotated_path,
            "defect_label": defect_label,
            "time": current_time,
            "frame_number": frame_number,
            "session_id": session_id,
            "detection_phrase": detection_phrase,
            "confidence": confidence,
            "defect_confidence": defect_confidence
        }
        
        return result
        
    except Exception as e:
        print(f"Error processing frame {frame_number}: {e}")
        return None

def save_results_to_csv(results: List[Dict[str, Any]]):
    """Save results to CSV file with specified columns"""
    # Prepare data for CSV with exact column structure requested
    csv_data = []
    for result in results:
        csv_data.append({
            'id': result['id'],
            'full_image_path': result['full_image_path'],
            'crop_path': result['crop_path'],
            'annotated_path': result['annotated_path'],
            'defect_label': result['defect_label'],
            'time': result['time']
        })
    
    df = pd.DataFrame(csv_data)
    
    # Check if CSV exists and append, otherwise create new
    if os.path.exists(CSV_PATH):
        try:
            existing_df = pd.read_csv(CSV_PATH)
            df = pd.concat([existing_df, df], ignore_index=True)
        except Exception as e:
            print(f"Error reading existing CSV: {e}, creating new file")
    
    # Save to CSV with exact column order
    df = df[['id', 'full_image_path', 'crop_path', 'annotated_path', 'defect_label', 'time']]
    df.to_csv(CSV_PATH, index=False)
    print(f"Results saved to {CSV_PATH}")

@app.post("/process-video/")
async def process_video(file: UploadFile = File(...), frame_skip: int = 30):
    """
    Process video file for box detection and defect classification
    Args:
        file: Video file upload
        frame_skip: Process every Nth frame (default 30)
    """
    
    if not file.filename:
        return JSONResponse(
            content={"error": "No file uploaded"}, 
            status_code=400
        )
    
    # Check video file extensions
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
    file_ext = os.path.splitext(file.filename.lower())[1]
    
    video_mime_types = {
        'video/mp4', 'video/avi', 'video/quicktime', 'video/x-msvideo',
        'video/x-ms-wmv', 'video/webm', 'video/x-flv'
    }
    
    if file_ext not in video_extensions and file.content_type not in video_mime_types:
        return JSONResponse(
            content={
                "error": f"Unsupported video type. Extension: {file_ext}, MIME: {file.content_type}. "
                        f"Supported extensions: {', '.join(video_extensions)}"
            }, 
            status_code=400
        )
    
    # Create temporary file for video
    temp_video_path = None
    try:
        # Read video file
        video_contents = await file.read()
        
        if len(video_contents) == 0:
            return JSONResponse(
                content={"error": "Empty video file uploaded"}, 
                status_code=400
            )
        
        # Check file size (adjust as needed)
        max_file_size = 100 * 1024 * 1024  # 100MB
        if len(video_contents) > max_file_size:
            return JSONResponse(
                content={"error": f"Video file too large. Max size: {max_file_size // (1024*1024)}MB"}, 
                status_code=400
            )
        
        print(f"Processing video: {file.filename} ({len(video_contents)} bytes)")
        
        # Create temporary video file
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_file:
            temp_video_path = tmp_file.name
            tmp_file.write(video_contents)
        
        print(f"Saved video to temporary file: {temp_video_path}")
        
        # Extract frames from video
        print("Extracting frames from video...")
        frames = extract_frames_from_video(temp_video_path, frame_skip=frame_skip)
        
        if len(frames) == 0:
            return JSONResponse(
                content={
                    "message": "No frames could be extracted from video",
                    "frames_processed": 0,
                    "results": []
                }
            )
        
        # Process frames
        session_id = str(uuid.uuid4())[:8]
        results = []
        frames_with_detections = 0
        frames_skipped = 0
        
        print(f"Processing {len(frames)} frames...")
        
        for i, (frame, frame_number) in enumerate(frames):
            print(f"Processing frame {i+1}/{len(frames)} (frame #{frame_number})...")
            
            result = process_video_frame(frame, frame_number, session_id)
            
            if result is not None:
                results.append(result)
                frames_with_detections += 1
                print(f"  ✓ Detection found: {result['detection_phrase']} -> {result['defect_label']} (QR: {result['id']})")
            else:
                frames_skipped += 1
                print(f"  - No detection, skipping frame")
        
        # Save results to CSV
        if results:
            save_results_to_csv(results)
        
        # Create annotated video if we have detections
        annotated_video_path = None
        if results:
            try:
                print("Creating annotated video...")
                annotated_video_path = create_annotated_video(
                    frames_results=results,
                    original_video_path=temp_video_path,
                    session_id=session_id,
                    fps=30  # Output FPS
                )
                print(f"Annotated video created: {annotated_video_path}")
            except Exception as e:
                print(f"Error creating annotated video: {e}")
                annotated_video_path = None
        
        # Create video processing summary
        processing_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        response_data = {
            "message": f"Successfully processed video with {frames_with_detections} detections",
            "video_filename": file.filename,
            "session_id": session_id,
            "timestamp": processing_time,
            "total_frames_extracted": len(frames),
            "frames_with_detections": frames_with_detections,
            "frames_skipped": frames_skipped,
            "frame_skip_interval": frame_skip,
            "annotated_video_path": annotated_video_path,  # NEW: Path to annotated video
            "results": results
        }
        
        return JSONResponse(content=response_data)
        
    except Exception as e:
        print(f"Video processing error: {e}")
        import traceback
        traceback.print_exc()
        
        return JSONResponse(
            content={"error": f"Video processing failed: {str(e)}"}, 
            status_code=500
        )
        
    finally:
        # Clean up temporary video file
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
                print(f"Cleaned up temporary video file: {temp_video_path}")
            except Exception as e:
                print(f"Warning: Could not delete temp video file: {e}")


@app.get("/download-video/{session_id}")
async def download_video(session_id: str):
    try:
        video_path = os.path.join(VIDEO_RESULTS_FOLDER, f"{session_id}_annotated_video.mp4")
        if not os.path.exists(video_path):
            return JSONResponse(
                content={"error": "Video not found"},
                status_code=404
            )

        return FileResponse(
            video_path,
            media_type="video/mp4",
            filename=f"{session_id}.mp4"
        )
    except Exception as e:
        return JSONResponse(
            content={"error": f"Failed to serve video: {str(e)}"},
            status_code=500
        )

@app.post("/detect-and-classify/")
async def detect_and_classify(file: UploadFile = File(...)):
    """Main endpoint for box detection and defect classification"""
    
    if not file.filename:
        return JSONResponse(
            content={"error": "No file uploaded"}, 
            status_code=400
        )
    
    # More comprehensive file type checking
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.jfif'}
    file_ext = os.path.splitext(file.filename.lower())[1]
    
    # Also check MIME type
    allowed_mime_types = {
        'image/jpeg', 'image/jpg', 'image/png', 'image/bmp', 
        'image/tiff', 'image/webp', 'image/x-ms-bmp'
    }
    
    if file_ext not in allowed_extensions and file.content_type not in allowed_mime_types:
        return JSONResponse(
            content={
                "error": f"Unsupported file type. Extension: {file_ext}, MIME: {file.content_type}. "
                        f"Supported extensions: {', '.join(allowed_extensions)}"
            }, 
            status_code=400
        )
    
    try:
        # Read and preprocess image
        file_contents = await file.read()
        
        if len(file_contents) == 0:
            return JSONResponse(
                content={"error": "Empty file uploaded"}, 
                status_code=400
            )
        
        # Additional file size check (optional, adjust as needed)
        max_file_size = 20 * 1024 * 1024  # 20MB
        if len(file_contents) > max_file_size:
            return JSONResponse(
                content={"error": f"File too large. Max size: {max_file_size // (1024*1024)}MB"}, 
                status_code=400
            )
        
        print(f"Processing file: {file.filename} ({len(file_contents)} bytes)")
        
        image = preprocess_image(file_contents)
        print(f"Processing image with shape: {image.shape}")
        
        # Detect boxes with single label per object
        print("Starting box detection...")
        boxes, logits, phrases = detect_boxes(image)
        print("Box detection completed")
        
        if len(boxes) == 0:
            print("No boxes detected")
            return JSONResponse(
                content={
                    "message": "No boxes detected in image",
                    "boxes_found": 0,
                    "results": []
                }
            )
        
        print(f"Detected {len(boxes)} box (highest confidence)")
        
        # Extract crops first to get defect classification
        print("Extracting crop...")
        try:
            crops = crop_boxes_from_image(image, boxes)
            print(f"Extracted {len(crops)} crop")
        except Exception as e:
            print(f"Error extracting crop: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        if len(crops) == 0:
            return JSONResponse(
                content={
                    "message": "No valid crop extracted",
                    "boxes_found": len(boxes),
                    "results": []
                }
            )
        
        # Classify defect for the crop
        crop = crops[0]  # We only have one crop now
        defect_label, defect_confidence = classify_defect(crop)
        
        # Create annotated image with custom annotation including defect results
        print("Creating annotated image...")
        try:
            annotated_image = custom_annotate(
                image_source=image, 
                boxes=boxes, 
                logits=logits, 
                phrases=phrases,
                defect_results=[(defect_label, defect_confidence)]
            )
            print("Annotated image created successfully")
        except Exception as e:
            print(f"Error creating annotated image: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        # Process the single crop
        results = []
        session_id = str(uuid.uuid4())[:8]
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Since we only have one crop now
        i = 0
        
        try:
            # Read QR code (or generate random if not found)
            qr_id = read_qr_code(crop)
            
            # Generate file paths
            full_image_path = os.path.join(FULL_IMAGES_FOLDER, f"{session_id}_{i}_full.jpg")
            crop_path = os.path.join(CROPS_FOLDER, f"{session_id}_{i}_crop.jpg")
            annotated_path = os.path.join(ANNOTATED_FOLDER, f"{session_id}_{i}_annotated.jpg")
            
            # Save images
            save_image_bgr(full_image_path, image)
            save_image_bgr(crop_path, crop)
            save_image_bgr(annotated_path, annotated_image)
            
            # Get the phrase (label) for this detection
            detection_phrase = phrases[i] if i < len(phrases) else "box"
            
            # Store result with all required CSV columns
            result = {
                "id": qr_id,
                "full_image_path": full_image_path,
                "crop_path": crop_path,
                "annotated_path": annotated_path,
                "defect_label": defect_label,
                "time": current_time,
                "box_index": i,
                "session_id": session_id,
                "detection_phrase": detection_phrase,
                "confidence": float(logits[i]) if i < len(logits) else 0.0,
                "defect_confidence": defect_confidence
            }
            
            results.append(result)
            print(f"Processed highest confidence box: {detection_phrase} -> {defect_label} (Defect Conf: {defect_confidence:.3f}) (QR: {qr_id}) [Detection Conf: {result['confidence']:.3f}]")
            
        except Exception as e:
            print(f"Error processing crop: {e}")
        
        # Save to CSV
        if results:
            save_results_to_csv(results)
        
        response_data = {
            "message": f"Successfully processed the highest confidence box",
            "boxes_found": len(boxes),
            "crops_processed": len(results),
            "session_id": session_id,
            "timestamp": current_time,
            "highest_confidence": results[0]["confidence"] if results else 0.0,
            "defect_confidence": results[0]["defect_confidence"] if results else 0.0,
            "results": results
        }
        
        return JSONResponse(content=response_data)
        
    except ValueError as e:
        return JSONResponse(
            content={"error": f"Invalid image: {str(e)}"}, 
            status_code=400
        )
    except Exception as e:
        print(f"Processing error: {e}")
        import traceback
        traceback.print_exc()
        
        return JSONResponse(
            content={"error": f"Processing failed: {str(e)}"}, 
            status_code=500
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "device": device,
        "models_loaded": {
            "grounding_dino": grounding_dino_model is not None,
            "defect_model": defect_model is not None
        }
    }

@app.get("/results/")
async def get_results():
    """Get all detection results from CSV"""
    try:
        if os.path.exists(CSV_PATH):
            df = pd.read_csv(CSV_PATH)
            return JSONResponse(content={
                "total_records": len(df),
                "results": df.to_dict('records')
            })
        else:
            return JSONResponse(content={
                "message": "No results found",
                "total_records": 0,
                "results": []
            })
    except Exception as e:
        return JSONResponse(
            content={"error": f"Error reading results: {str(e)}"}, 
            status_code=500
        )

@app.post("/debug-image/")
async def debug_image(file: UploadFile = File(...)):
    """Debug endpoint to analyze image loading issues"""
    if not file.filename:
        return JSONResponse(content={"error": "No file uploaded"}, status_code=400)
    
    try:
        file_contents = await file.read()
        file_size = len(file_contents)
        file_ext = os.path.splitext(file.filename.lower())[1]
        
        debug_info = {
            "filename": file.filename,
            "file_extension": file_ext,
            "content_type": file.content_type,
            "file_size_bytes": file_size,
            "file_size_mb": round(file_size / (1024 * 1024), 2),
            "first_bytes": file_contents[:20].hex() if file_size >= 20 else file_contents.hex()
        }
        
        # Test different loading methods
        loading_results = {}
        
        # Test PIL
        try:
            image_stream = io.BytesIO(file_contents)
            img = Image.open(image_stream)
            loading_results["PIL_basic"] = {
                "success": True,
                "mode": img.mode,
                "size": img.size,
                "format": img.format
            }
        except Exception as e:
            loading_results["PIL_basic"] = {
                "success": False,
                "error": str(e)
            }
        
        # Test OpenCV
        try:
            nparr = np.frombuffer(file_contents, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_bgr is not None:
                loading_results["OpenCV"] = {
                    "success": True,
                    "shape": img_bgr.shape,
                    "dtype": str(img_bgr.dtype)
                }
            else:
                loading_results["OpenCV"] = {
                    "success": False,
                    "error": "cv2.imdecode returned None"
                }
        except Exception as e:
            loading_results["OpenCV"] = {
                "success": False,
                "error": str(e)
            }
        
        # Test our preprocessing function
        try:
            img_array = preprocess_image(file_contents)
            loading_results["preprocess_function"] = {
                "success": True,
                "shape": img_array.shape,
                "dtype": str(img_array.dtype),
                "min_val": float(img_array.min()),
                "max_val": float(img_array.max())
            }
        except Exception as e:
            loading_results["preprocess_function"] = {
                "success": False,
                "error": str(e)
            }
        
        return JSONResponse(content={
            "debug_info": debug_info,
            "loading_results": loading_results
        })
        
    except Exception as e:
        return JSONResponse(
            content={"error": f"Debug failed: {str(e)}"}, 
            status_code=500
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)