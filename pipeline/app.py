import os
import io
import uuid
import torch
import pandas as pd
import cv2
import numpy as np
import uvicorn
from datetime import datetime
import tempfile
import time
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Any, Tuple, Optional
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
VIDEO_RESULTS_FOLDER = "video_results"
CSV_PATH = "detection_results.csv"

# Create only video results directory
os.makedirs(VIDEO_RESULTS_FOLDER, exist_ok=True)

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Global dictionary to track QR IDs and their defect status per session
session_qr_tracker = {}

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

def get_highest_confidence_detection(boxes: torch.Tensor, logits: torch.Tensor, 
                                   phrases: List[str]) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Keep only the detection with the highest confidence score"""
    if len(boxes) == 0:
        return boxes, logits, phrases
    
    highest_conf_idx = torch.argmax(logits).item()
    best_box = boxes[highest_conf_idx:highest_conf_idx+1]
    best_logit = logits[highest_conf_idx:highest_conf_idx+1]
    best_phrase = [phrases[highest_conf_idx]]
    
    return best_box, best_logit, best_phrase

def detect_boxes_in_frame(frame: np.ndarray) -> tuple:
    """Detect boxes using GroundingDINO in a single frame"""
    import tempfile
    
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
        temp_path = tmp_file.name
    
    try:
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(temp_path, frame_bgr)
        
        image_source, processed_image = load_image(temp_path)
        
        boxes, logits, phrases = predict(
            model=grounding_dino_model,
            image=processed_image,
            caption="cardboard box, plastic box, paper box, carton box, box",
            box_threshold=0.35,
            text_threshold=0.20,
            device=device
        )
        
        if len(boxes) > 0:
            boxes, logits, phrases = get_highest_confidence_detection(boxes, logits, phrases)
        
        return boxes, logits, phrases
        
    finally:
        try:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        except (OSError, PermissionError):
            pass

def crop_boxes_from_frame(frame: np.ndarray, boxes: torch.Tensor) -> List[np.ndarray]:
    """Extract crops from detected boxes"""
    if len(boxes) == 0:
        return []
    
    h, w, _ = frame.shape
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
            crop = frame[y1:y2, x1:x2]
            if crop.shape[0] > 0 and crop.shape[1] > 0:
                crops.append(crop)
    
    return crops

def read_qr_code(image: np.ndarray) -> Optional[str]:
    """Read QR code from image, return None if not found"""
    try:
        detector = cv2.QRCodeDetector()
        data, _, _ = detector.detectAndDecode(image)
        if data and data.strip():
            return data.strip()
        else:
            return None
    except Exception as e:
        return None

def classify_defect(crop: np.ndarray) -> str:
    """Classify crop as defective or not defective"""
    try:
        if crop.shape[0] == 0 or crop.shape[1] == 0:
            return "unknown"
        
        img = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
        
        tensor = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        
        with torch.no_grad():
            pred = defect_model(tensor)
            if pred.shape[1] == 2:
                predicted_class = pred.argmax(dim=1).item()
                label = "defective" if predicted_class == 1 else "not defective"
            else:
                sigmoid_output = torch.sigmoid(pred).item()
                label = "defective" if sigmoid_output > 0.9414017796516418 else "not defective"
        
        return label
    except Exception as e:
        return "unknown"

def custom_annotate_frame(frame: np.ndarray, boxes: torch.Tensor, 
                         phrases: List[str], defect_label: str, has_qr: bool = True) -> np.ndarray:
    """Custom annotation function without confidence scores"""
    if isinstance(frame, np.ndarray):
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)
        pil_img = Image.fromarray(frame)
    else:
        pil_img = frame
    
    draw = ImageDraw.Draw(pil_img)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except:
            font = ImageFont.load_default()
    
    H, W = pil_img.size[1], pil_img.size[0]
    
    for i, (box, phrase) in enumerate(zip(boxes, phrases)):
        box = box * torch.tensor([W, H, W, H])
        box[:2] -= box[2:] / 2
        box[2:] += box[:2]
        
        x1, y1, x2, y2 = box.int().tolist()
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        
        # Color coding based on QR availability and defect status
        if not has_qr:
            # Orange for boxes without QR codes
            box_color = (255, 165, 0)
            text_bg_color = (255, 165, 0, 200)
            display_label = f"{phrase}\nNo QR Code"
        elif defect_label == "defective":
            box_color = (255, 0, 0)
            text_bg_color = (255, 0, 0, 200)
            display_label = f"{phrase}\n{defect_label}"
        elif defect_label == "not defective":
            box_color = (0, 255, 0)
            text_bg_color = (0, 255, 0, 200)
            display_label = f"{phrase}\n{defect_label}"
        else:
            box_color = (255, 255, 0)
            text_bg_color = (255, 255, 0, 200)
            display_label = f"{phrase}\n{defect_label}"
        
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=4)
        
        lines = display_label.split('\n')
        line_heights = []
        line_widths = []
        
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_widths.append(bbox[2] - bbox[0])
            line_heights.append(bbox[3] - bbox[1])
        
        text_width = max(line_widths)
        text_height = sum(line_heights) + 8 * (len(lines) - 1)
        
        text_x = x1
        text_y = max(0, y1 - text_height - 15) if y1 - text_height - 15 > 0 else y1 + 8
        
        overlay = Image.new('RGBA', pil_img.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        
        overlay_draw.rectangle(
            [text_x - 8, text_y - 8, text_x + text_width + 8, text_y + text_height + 8],
            fill=text_bg_color
        )
        
        pil_img = Image.alpha_composite(pil_img.convert('RGBA'), overlay).convert('RGB')
        draw = ImageDraw.Draw(pil_img)
        
        current_y = text_y
        for line in lines:
            draw.text((text_x, current_y), line, fill=(255, 255, 255), font=font)
            current_y += line_heights[lines.index(line)] + 8
    
    return np.array(pil_img)

def should_process_qr_id(session_id: str, qr_id: str, defect_label: str) -> bool:
    """Check if QR ID should be processed and update tracker"""
    if session_id not in session_qr_tracker:
        session_qr_tracker[session_id] = {}
    
    if qr_id not in session_qr_tracker[session_id]:
        session_qr_tracker[session_id][qr_id] = defect_label
        return True
    else:
        existing_status = session_qr_tracker[session_id][qr_id]
        if existing_status == "not defective" and defect_label == "defective":
            session_qr_tracker[session_id][qr_id] = "defective"
            return True
        return False

def process_video_direct(video_path: str, session_id: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Process video directly and create annotated version"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Setup output video
    output_video_path = os.path.join(VIDEO_RESULTS_FOLDER, f"{session_id}_annotated_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video writer")
    
    # Initialize tracking
    session_qr_tracker[session_id] = {}
    results = []
    frame_count = 0
    
    print("Starting video processing...")
    start_time = time.time()
    last_update_time = start_time
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        if frame_count % 5 != 0:
            continue
        
        current_time = time.time()
        
        # Progress reporting every second
        if current_time - last_update_time >= 1.0:
            elapsed = current_time - start_time
            progress = frame_count / total_frames
            estimated_total = elapsed / progress if progress > 0 else 0
            remaining = max(0, estimated_total - elapsed)
            
            # Create progress bar
            bar_length = 50
            filled_length = int(bar_length * progress)
            bar = '█' * filled_length + '░' * (bar_length - filled_length)
            
            # Format time display
            elapsed_min, elapsed_sec = divmod(int(elapsed), 60)
            remaining_min, remaining_sec = divmod(int(remaining), 60)
            
            # Print progress with carriage return to update same line
            print(f"\r[{bar}] {progress*100:.1f}% | "
                  f"Frame {frame_count}/{total_frames} | "
                  f"Elapsed {elapsed_min:02d}:{elapsed_sec:02d} | "
                  f"ETA {remaining_min:02d}:{remaining_sec:02d} | "
                  f"Detections: {len(results)}", end='', flush=True)
            
            last_update_time = current_time
        
        # Convert to RGB for processing
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect boxes
        boxes, logits, phrases = detect_boxes_in_frame(frame_rgb)
        
        annotated_frame = frame.copy()  # Default to original frame
        
        if len(boxes) > 0:
            crops = crop_boxes_from_frame(frame_rgb, boxes)
            
            if len(crops) > 0:
                crop = crops[0]
                defect_label = classify_defect(crop)
                qr_id = read_qr_code(crop)
                
                # Only save to results if QR code was successfully read
                if qr_id is not None:
                    # Check if we should process this QR ID
                    if should_process_qr_id(session_id, qr_id, defect_label):
                        detection_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        
                        result = {
                            "session_id": session_id,
                            "id": qr_id,
                            "defect_label": defect_label,
                            "time": detection_time,
                            "frame_number": frame_count
                        }
                        results.append(result)
                    
                    # Annotate frame with QR data
                    annotated_rgb = custom_annotate_frame(
                        frame_rgb, boxes, phrases, defect_label, has_qr=True
                    )
                else:
                    # Annotate frame showing no QR code found
                    annotated_rgb = custom_annotate_frame(
                        frame_rgb, boxes, phrases, defect_label, has_qr=False
                    )
                
                annotated_frame = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        
        # Write frame to output video
        out.write(annotated_frame)
    
    cap.release()
    out.release()
    
    total_time = time.time() - start_time
    total_min, total_sec = divmod(int(total_time), 60)
    
    # Final progress line
    print(f"\r[{'█' * 50}] 100.0% | "
          f"Frame {total_frames}/{total_frames} | "
          f"Total {total_min:02d}:{total_sec:02d} | "
          f"Detections: {len(results)}")
    print(f"✅ Video processing completed successfully!")
    
    return output_video_path, results

def save_results_to_csv(results: List[Dict[str, Any]]):
    """Save results to CSV file"""
    csv_data = []
    for result in results:
        csv_data.append({
            'session_id': result['session_id'],
            'id': result['id'],
            'defect_label': result['defect_label'],
            'time': result['time']
        })
    
    df = pd.DataFrame(csv_data)
    
    if os.path.exists(CSV_PATH):
        try:
            existing_df = pd.read_csv(CSV_PATH)
            df = pd.concat([existing_df, df], ignore_index=True)
        except Exception as e:
            print(f"Error reading existing CSV: {e}, creating new file")
    
    df = df[['session_id', 'id', 'defect_label', 'time']]
    df.to_csv(CSV_PATH, index=False)

@app.post("/process-video/")
async def process_video(file: UploadFile = File(...)):
    """Process video file and return annotated video"""
    
    if not file.filename:
        return JSONResponse(content={"error": "No file uploaded"}, status_code=400)
    
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}
    file_ext = os.path.splitext(file.filename.lower())[1]
    
    video_mime_types = {
        'video/mp4', 'video/avi', 'video/quicktime', 'video/x-msvideo',
        'video/x-ms-wmv', 'video/webm', 'video/x-flv'
    }
    
    if file_ext not in video_extensions and file.content_type not in video_mime_types:
        return JSONResponse(
            content={
                "error": f"Unsupported video type. Extension: {file_ext}, MIME: {file.content_type}"
            }, 
            status_code=400
        )
    
    temp_video_path = None
    try:
        video_contents = await file.read()
        
        if len(video_contents) == 0:
            return JSONResponse(content={"error": "Empty video file uploaded"}, status_code=400)
        
        max_file_size = 200 * 1024 * 1024  # 200MB
        if len(video_contents) > max_file_size:
            return JSONResponse(content={"error": "Video file too large. Max size: 200MB"}, status_code=400)
        
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_file:
            temp_video_path = tmp_file.name
            tmp_file.write(video_contents)
        
        session_id = str(uuid.uuid4())[:8]
        processing_start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Process video directly
        annotated_video_path, results = process_video_direct(temp_video_path, session_id)
        
        # Save results to CSV only if there are valid QR detections
        if results:
            save_results_to_csv(results)
        
        processing_end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Return video with metadata in body
        return JSONResponse(content={
            "video_url": f"/download-video/{session_id}",
            "x_session_id": session_id,
            "x_processing_time": processing_end_time,
            "x_total_detections": len(results)
        })
        
    except Exception as e:
        return JSONResponse(content={"error": f"Video processing failed: {str(e)}"}, status_code=500)
        
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.unlink(temp_video_path)
            except Exception:
                pass

@app.get("/download-video/{session_id}")
async def download_video(session_id: str):
    """Download the processed video"""
    try:
        # Verify session_id format (should be 8 character UUID)
        if len(session_id) != 8:
            return JSONResponse(content={"error": "Invalid session ID format"}, status_code=400)
        
        video_path = os.path.join(VIDEO_RESULTS_FOLDER, f"{session_id}_annotated_video.mp4")
        
        if not os.path.exists(video_path):
            print(f"Video not found at: {video_path}")
            
            # Check if there are any videos in the folder for debugging
            if os.path.exists(VIDEO_RESULTS_FOLDER):
                existing_files = os.listdir(VIDEO_RESULTS_FOLDER)
                print(f"Available files in {VIDEO_RESULTS_FOLDER}: {existing_files}")
            
            return JSONResponse(content={"error": "Video not found"}, status_code=404)

        print(f"Serving video: {video_path}")
        return FileResponse(
            video_path,
            media_type="video/mp4",
            filename=f"{session_id}_annotated_video.mp4"
        )
    except Exception as e:
        print(f"Error serving video: {e}")
        return JSONResponse(content={"error": f"Failed to serve video: {str(e)}"}, status_code=500)

@app.get("/session-details/{session_id}")
async def get_session_details(session_id: str):
    """Get complete session details with counts and defective QR IDs with timestamps"""
    try:
        # Verify session_id format
        if len(session_id) != 8:
            return JSONResponse(content={"error": "Invalid session ID format"}, status_code=400)
        
        if not os.path.exists(CSV_PATH):
            print(f"CSV file not found: {CSV_PATH}")
            return JSONResponse(content={"error": "No data found"}, status_code=404)
        
        df = pd.read_csv(CSV_PATH)
        print(f"Loaded CSV with {len(df)} total records")
        
        # Debug: Print unique session IDs in CSV
        unique_sessions = df['session_id'].unique()
        print(f"Available session IDs in CSV: {unique_sessions}")
        
        session_data = df[df['session_id'] == session_id]
        print(f"Found {len(session_data)} records for session_id: {session_id}")
        
        if len(session_data) == 0:
            return JSONResponse(content={
                "error": f"Session not found: {session_id}",
                "available_sessions": unique_sessions.tolist()
            }, status_code=404)
        
        defective_count = len(session_data[session_data['defect_label'] == 'defective'])
        non_defective_count = len(session_data[session_data['defect_label'] == 'not defective'])
        total_products = len(session_data)
        video_name=f"{session_id}_annotated_video.mp4"
        
        # Get defective products with timestamps
        defective_data = session_data[session_data['defect_label'] == 'defective']
        defective_qr_details = []
        
        for _, row in defective_data.iterrows():
            defective_qr_details.append({
                "id": row['id'],
                "detected_at": row['time']
            })
        
        print(f"Session {session_id} - Total: {total_products}, Defective: {defective_count}, OK: {non_defective_count}")
        
        return JSONResponse(content={
            "session_id": session_id,
            "video_name": video_name,
            "total_products": total_products,
            "defective_count": defective_count,
            "non_defective_count": non_defective_count,
            "defective_products": defective_qr_details
        })
        
    except Exception as e:
        print(f"Error retrieving session details: {e}")
        return JSONResponse(content={"error": f"Error retrieving session details: {str(e)}"}, status_code=500)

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

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)