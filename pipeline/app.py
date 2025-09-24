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
import json
import base64
import shutil
import glob
from collections import Counter, defaultdict
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Any, Tuple, Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO

app = FastAPI(title="Defect-First Detection & QR Classification API")

# Configuration
DEFECT_MODEL_PATH = "models/defect_dt.pt"
VIDEO_RESULTS_FOLDER = "video_results"
CSV_PATH = "defect_detection_results.csv"

# Create video results directory
os.makedirs(VIDEO_RESULTS_FOLDER, exist_ok=True)

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Global dictionary to track QR IDs and their defect status per session
session_qr_tracker = {}

# Global dictionary to track processing status
processing_status = {}

# Global dictionary to track QR detections over time for final decision making
session_qr_history = {}

# WebSocket connections manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.session_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections.append(websocket)
        self.session_connections[session_id] = websocket

    def disconnect(self, websocket: WebSocket, session_id: str = None):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        if session_id and session_id in self.session_connections:
            del self.session_connections[session_id]

    async def send_personal_message(self, message: str, websocket: WebSocket):
        try:
            await websocket.send_text(message)
        except:
            pass

    async def send_session_message(self, message: str, session_id: str):
        if session_id in self.session_connections:
            try:
                await self.session_connections[session_id].send_text(message)
            except:
                pass

manager = ConnectionManager()

def clean_old_videos():
    """Clean all old videos from video_results folder"""
    try:
        # Get all files in the video results folder
        video_files = glob.glob(os.path.join(VIDEO_RESULTS_FOLDER, "*"))
        
        for file_path in video_files:
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
                    print(f"Deleted old video file: {os.path.basename(file_path)}")
            except Exception as e:
                print(f"Error deleting {file_path}: {e}")
        
        print(f"Video cleanup completed. Cleared {len(video_files)} files from {VIDEO_RESULTS_FOLDER}")
        
    except Exception as e:
        print(f"Error during video cleanup: {e}")

def load_defect_detection_model():
    """Load defect detection model using YOLO"""
    try:
        model = YOLO(DEFECT_MODEL_PATH)
        print("Defect detection model loaded successfully")
        return model
    except Exception as e:
        print(f"Error loading defect detection model: {e}")
        raise

# Load model
defect_detection_model = load_defect_detection_model()

def create_session_placeholder(session_id: str):
    """Create a placeholder entry for the session in CSV when session starts"""
    try:
        placeholder_data = [{
            'session_id': session_id,
            'qr_id': None,  # Will be null/empty
            'defect_label': None,  # Will be null/empty
            'time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }]
        
        df_placeholder = pd.DataFrame(placeholder_data)
        
        # Load existing data if CSV exists
        if os.path.exists(CSV_PATH):
            try:
                existing_df = pd.read_csv(CSV_PATH)
                # Check if session already has a placeholder
                if not (existing_df['session_id'] == session_id).any():
                    df_combined = pd.concat([existing_df, df_placeholder], ignore_index=True)
                else:
                    df_combined = existing_df
            except Exception as e:
                print(f"Error reading existing CSV for placeholder: {e}")
                df_combined = df_placeholder
        else:
            df_combined = df_placeholder
        
        # Ensure column order
        column_order = ['session_id', 'qr_id', 'defect_label', 'time']
        df_combined = df_combined[column_order]
        df_combined.to_csv(CSV_PATH, index=False)
        print(f"Created session placeholder for: {session_id}")
        
    except Exception as e:
        print(f"Error creating session placeholder: {e}")

def remove_session_placeholder(session_id: str):
    """Remove placeholder entry for session (called when real products are found)"""
    try:
        if not os.path.exists(CSV_PATH):
            return
        
        df = pd.read_csv(CSV_PATH)
        
        # Remove rows where session_id matches and qr_id is null/empty
        df_filtered = df[~((df['session_id'] == session_id) & (df['qr_id'].isna() | (df['qr_id'] == '')))]
        
        # Save back to CSV
        column_order = ['session_id', 'qr_id', 'defect_label', 'time']
        df_filtered = df_filtered[column_order]
        df_filtered.to_csv(CSV_PATH, index=False)
        print(f"Removed session placeholder for: {session_id}")
        
    except Exception as e:
        print(f"Error removing session placeholder: {e}")

def detect_defects_in_frame(frame: np.ndarray, confidence_threshold: float = 0.25) -> List[Dict[str, Any]]:
    """Detect defects using YOLO model and return all detections with bounding boxes"""
    try:
        # Run YOLO prediction on the entire frame
        results = defect_detection_model.predict(source=frame, conf=confidence_threshold, verbose=False)
        
        detections = []
        
        # Process results - get ALL defect detections
        if len(results) > 0 and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                # Get coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Get confidence and class
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                # Map class ID to defect label (adjust based on your model's classes)
                if class_id == 0:
                    defect_label = "defective"
                elif class_id == 1:
                    defect_label = "not defective"
                else:
                    defect_label = "unknown"
                
                detections.append({
                    'coordinates': [float(x1), float(y1), float(x2), float(y2)],
                    'confidence': confidence,
                    'class_id': class_id,
                    'defect_label': defect_label
                })
        
        # Sort by confidence (highest first)
        if detections:
            detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detections
        
    except Exception as e:
        print(f"Error in defect detection: {e}")
        return []

def crop_detection_from_frame(frame: np.ndarray, coordinates: List[float]) -> Optional[np.ndarray]:
    """Extract crop from detected defect coordinates"""
    try:
        x1, y1, x2, y2 = coordinates
        h, w = frame.shape[:2]
        
        # Clamp coordinates to image boundaries
        x1 = max(0, min(int(x1), w-1))
        y1 = max(0, min(int(y1), h-1))
        x2 = max(0, min(int(x2), w-1))
        y2 = max(0, min(int(y2), h-1))
        
        # Ensure valid crop dimensions
        if x2 > x1 and y2 > y1:
            crop = frame[y1:y2, x1:x2]
            if crop.shape[0] > 0 and crop.shape[1] > 0:
                return crop
        
        return None
        
    except Exception as e:
        print(f"Error cropping detection: {e}")
        return None

def read_qr_or_barcode_from_crop(crop: np.ndarray) -> Optional[str]:
    """Read QR code or Barcode from cropped detection area, return None if not found"""
    try:
        # First try QR code detection
        qr_detector = cv2.QRCodeDetector()
        qr_data, _, _ = qr_detector.detectAndDecode(crop)
        if qr_data and qr_data.strip():
            return qr_data.strip()
        
        # If no QR code found, try barcode detection using pyzbar
        try:
            import pyzbar.pyzbar as pyzbar
            barcodes = pyzbar.decode(crop)
            if barcodes:
                # Return the first barcode found
                barcode_data = barcodes[0].data.decode('utf-8')
                if barcode_data and barcode_data.strip():
                    return barcode_data.strip()
        except ImportError:
            # pyzbar not installed, skip barcode detection
            print("pyzbar not installed, skipping barcode detection")
            pass
        except Exception as e:
            print(f"Error reading barcode: {e}")
        
        return None
        
    except Exception as e:
        print(f"Error reading QR/Barcode: {e}")
        return None

def annotate_frame_with_defect(frame: np.ndarray, detection: Dict[str, Any], 
                              has_code: bool = False, code_id: str = None) -> np.ndarray:
    """Annotate frame with defect detection results - only when QR/Barcode is present"""
    
    # Skip annotation if no QR code or barcode is found
    if not has_code:
        return frame
    
    if isinstance(frame, np.ndarray):
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        pil_img = frame
    
    draw = ImageDraw.Draw(pil_img)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except:
            font = ImageFont.load_default()
    
    coordinates = detection['coordinates']
    defect_label = detection['defect_label']
    confidence = detection['confidence']
    
    x1, y1, x2, y2 = [int(coord) for coord in coordinates]
    
    # Only Red and Green colors for code-enabled detections
    if defect_label == "defective":
        box_color = (255, 0, 0)  # Red
        text_bg_color = (255, 0, 0, 200)
        display_label = f"Defective\nID: {code_id[:8] if code_id else 'N/A'}"
    elif defect_label == "not defective":
        box_color = (0, 255, 0)  # Green
        text_bg_color = (0, 255, 0, 200)
        display_label = f"Good\nID: {code_id[:8] if code_id else 'N/A'}"
    else:
        # Skip unknown classifications
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    # Draw bounding box
    draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)
    
    # Draw label
    lines = display_label.split('\n')
    line_heights = []
    line_widths = []
    
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])
    
    text_width = max(line_widths) if line_widths else 0
    text_height = sum(line_heights) + 5 * (len(lines) - 1)
    
    text_x = x1
    text_y = max(0, y1 - text_height - 10) if y1 - text_height - 10 > 0 else y1 + 5
    
    # Draw text background
    overlay = Image.new('RGBA', pil_img.size, (255, 255, 255, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    
    overlay_draw.rectangle(
        [text_x - 5, text_y - 5, text_x + text_width + 10, text_y + text_height + 10],
        fill=text_bg_color
    )
    
    pil_img = Image.alpha_composite(pil_img.convert('RGBA'), overlay).convert('RGB')
    draw = ImageDraw.Draw(pil_img)
    
    # Draw text
    current_y = text_y
    for i, line in enumerate(lines):
        draw.text((text_x, current_y), line, fill=(255, 255, 255), font=font)
        current_y += line_heights[i] + 5
    
    # Convert back to BGR for OpenCV
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def track_code_detection_history(session_id: str, code_id: str, defect_label: str, frame_number: int):
    """Track QR/Barcode detection history for final decision making"""
    if session_id not in session_qr_history:
        session_qr_history[session_id] = {}
    
    if code_id not in session_qr_history[session_id]:
        session_qr_history[session_id][code_id] = {
            'detections': [],
            'first_frame': frame_number,
            'last_frame': frame_number
        }
    
    # Add detection to history
    session_qr_history[session_id][code_id]['detections'].append({
        'frame': frame_number,
        'label': defect_label
    })
    session_qr_history[session_id][code_id]['last_frame'] = frame_number

def get_final_code_decision(session_id: str, code_id: str) -> str:
    """
    Get final decision for Code ID using Mode strategy (without skipping frames)
    Returns the most frequent label from all detections
    """
    if session_id not in session_qr_history or code_id not in session_qr_history[session_id]:
        return "unknown"
    
    detections = session_qr_history[session_id][code_id]['detections']
    
    # استخدم كل الفريمات بدون تجاهل
    labels = [d['label'] for d in detections]
    
    if not labels:
        return "unknown"
    
    # Use Counter to find most frequent label (Mode)
    label_counts = Counter(labels)
    most_common_label = label_counts.most_common(1)[0][0]
    
    return most_common_label

def should_save_code_detection_final(session_id: str, code_id: str) -> bool:
    """Check if Code ID should be saved to final results (avoid duplicates)"""
    if session_id not in session_qr_tracker:
        session_qr_tracker[session_id] = set()
    
    if code_id not in session_qr_tracker[session_id]:
        session_qr_tracker[session_id].add(code_id)
        return True
    
    return False

def save_realtime_video(annotated_frames: List[np.ndarray], session_id: str, fps: int = 30) -> str:
    """Save real-time annotated frames as video file"""
    
    if not annotated_frames:
        raise ValueError("No frames to save")
    
    # Clean old videos before saving new one
    clean_old_videos()
    
    # Get frame dimensions from first frame
    height, width = annotated_frames[0].shape[:2]
    
    # Setup output video path
    output_video_path = os.path.join(VIDEO_RESULTS_FOLDER, f"{session_id}_realtime_annotated.mp4")
    
    # Try different codec options
    codec_options = [
        ('mp4v', '.mp4'),  # MPEG-4 Part 2
        ('XVID', '.avi'),  # Xvid codec
        ('MJPG', '.avi'),  # Motion JPEG
        ('H264', '.mp4'),  # H.264 (if available)
    ]
    
    out = None
    final_output_path = None
    
    for codec, extension in codec_options:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            test_output_path = os.path.join(VIDEO_RESULTS_FOLDER, f"{session_id}_realtime_annotated{extension}")
            
            # Test if codec works
            test_out = cv2.VideoWriter(test_output_path, fourcc, fps, (width, height))
            
            if test_out.isOpened():
                print(f"Successfully initialized VideoWriter with codec: {codec}")
                out = test_out
                final_output_path = test_output_path
                break
            else:
                test_out.release()
                # Clean up failed file if it was created
                if os.path.exists(test_output_path):
                    try:
                        os.unlink(test_output_path)
                    except:
                        pass
                        
        except Exception as e:
            print(f"Failed to initialize codec {codec}: {e}")
            continue
    
    if out is None or not out.isOpened():
        raise RuntimeError("Could not initialize video writer with any available codec")
    
    try:
        # Write all frames
        for frame in annotated_frames:
            # Ensure frame dimensions match
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            
            success = out.write(frame)
            if not success:
                print(f"Warning: Failed to write frame")
        
        print(f"Successfully saved {len(annotated_frames)} frames to {final_output_path}")
        
    except Exception as e:
        print(f"Error writing frames: {e}")
        raise
    finally:
        if out:
            out.release()
    
    # Verify output file was created and has size > 0
    if not os.path.exists(final_output_path) or os.path.getsize(final_output_path) == 0:
        raise RuntimeError("Output video file was not created properly")
    
    return final_output_path

def process_defect_first_pipeline(video_path: str, session_id: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Process video with defect-first pipeline: defect detection -> QR check -> save if QR exists"""
    
    # Clean old videos before starting new processing
    clean_old_videos()
    
    # Update processing status
    processing_status[session_id] = {
        "status": "processing",
        "progress": 0,
        "current_stage": "initializing"
    }
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        processing_status[session_id]["status"] = "failed"
        processing_status[session_id]["error"] = f"Could not open video file: {video_path}"
        raise ValueError(f"Could not open video file: {video_path}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Validate video properties
    if fps <= 0 or total_frames <= 0 or width <= 0 or height <= 0:
        cap.release()
        processing_status[session_id]["status"] = "failed"
        processing_status[session_id]["error"] = f"Invalid video properties: {width}x{height}, {fps} FPS, {total_frames} frames"
        raise ValueError(f"Invalid video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Ensure output directory exists
    os.makedirs(VIDEO_RESULTS_FOLDER, exist_ok=True)
    
    # Setup output video with better codec selection
    output_video_path = os.path.join(VIDEO_RESULTS_FOLDER, f"{session_id}_defect_annotated.mp4")
    
    # Try different codec options in order of preference
    codec_options = [
        ('mp4v', '.mp4'),  # MPEG-4 Part 2
        ('XVID', '.avi'),  # Xvid codec
        ('MJPG', '.avi'),  # Motion JPEG
        ('H264', '.mp4'),  # H.264 (if available)
    ]
    
    out = None
    final_output_path = None
    
    for codec, extension in codec_options:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            test_output_path = os.path.join(VIDEO_RESULTS_FOLDER, f"{session_id}_defect_annotated{extension}")
            
            # Test if codec works
            test_out = cv2.VideoWriter(test_output_path, fourcc, fps, (width, height))
            
            if test_out.isOpened():
                print(f"Successfully initialized VideoWriter with codec: {codec}")
                out = test_out
                final_output_path = test_output_path
                break
            else:
                test_out.release()
                # Clean up failed file if it was created
                if os.path.exists(test_output_path):
                    try:
                        os.unlink(test_output_path)
                    except:
                        pass
                        
        except Exception as e:
            print(f"Failed to initialize codec {codec}: {e}")
            continue
    
    if out is None or not out.isOpened():
        cap.release()
        processing_status[session_id]["status"] = "failed"
        processing_status[session_id]["error"] = "Could not initialize video writer with any available codec"
        
        # Additional debugging information
        import platform
        system_info = {
            "platform": platform.system(),
            "opencv_version": cv2.__version__,
            "video_path_exists": os.path.exists(video_path),
            "output_folder_exists": os.path.exists(VIDEO_RESULTS_FOLDER),
            "output_folder_writable": os.access(VIDEO_RESULTS_FOLDER, os.W_OK)
        }
        
        processing_status[session_id]["debug_info"] = system_info
        print(f"Debug info: {system_info}")
        
        raise RuntimeError("Could not initialize video writer with any available codec")
    
    # Initialize tracking
    session_qr_tracker[session_id] = set()
    session_qr_history[session_id] = {}
    frame_count = 0
    total_detections = 0
    total_qr_found = 0
    
    # Track if any products were found (to decide whether to remove placeholder)
    products_found = False
    
    print("Starting defect-first video processing...")
    processing_status[session_id]["current_stage"] = "processing_frames"
    start_time = time.time()
    last_update_time = start_time
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            current_time = time.time()
            
            # Update progress
            progress = frame_count / total_frames
            processing_status[session_id]["progress"] = int(progress * 100)
            
            # Progress reporting every second
            if current_time - last_update_time >= 1.0:
                elapsed = current_time - start_time
                estimated_total = elapsed / progress if progress > 0 else 0
                remaining = max(0, estimated_total - elapsed)
                
                print(f"Progress: {progress*100:.1f}% | "
                      f"Frame {frame_count}/{total_frames} | "
                      f"Total Detections: {total_detections} | "
                      f"QR Found: {total_qr_found}")
                
                last_update_time = current_time
            
            # Start with the original frame
            annotated_frame = frame.copy()
            
            # Stage 1: Defect Detection on entire frame
            detections = detect_defects_in_frame(frame, confidence_threshold=0.25)
            total_detections += len(detections)
            
            if detections:
                # Process each defect detection
                for i, detection in enumerate(detections):
                    detection_coords = detection['coordinates']
                    defect_label = detection['defect_label']
                    confidence = detection['confidence']
                    
                    # Stage 2: Crop the detected area
                    crop = crop_detection_from_frame(frame, detection_coords)
                    
                    if crop is not None:
                        # Stage 3: Check for QR code or barcode in the cropped area
                        code_id = read_qr_or_barcode_from_crop(crop)
                        
                        if code_id is not None:
                            # QR code or barcode found
                            total_qr_found += 1
                            
                            # Only track and save if confidence >= 0.5
                            if confidence >= 0.5:
                                track_code_detection_history(session_id, code_id, defect_label, frame_count)
                                # Mark that products were found
                                if not products_found:
                                    products_found = True
                            
                            # Annotate frame with code data (only for code detections)
                            annotated_frame = annotate_frame_with_defect(
                                annotated_frame, detection, has_code=True, code_id=code_id
                            )
            
            # Ensure frame dimensions match what VideoWriter expects
            if annotated_frame.shape[1] != width or annotated_frame.shape[0] != height:
                annotated_frame = cv2.resize(annotated_frame, (width, height))
            
            # Write frame to output video
            success = out.write(annotated_frame)
            if not success:
                print(f"Warning: Failed to write frame {frame_count}")
                
    except Exception as e:
        print(f"Error during frame processing: {e}")
        raise
    finally:
        # Always clean up resources
        cap.release()
        if out:
            out.release()
    
    # Verify output file was created and has size > 0
    if not os.path.exists(final_output_path) or os.path.getsize(final_output_path) == 0:
        processing_status[session_id]["status"] = "failed"
        processing_status[session_id]["error"] = "Output video file was not created properly"
        raise RuntimeError("Output video file was not created properly")
    
    # Process final results using Mode strategy (only for confidence >= 0.5)
    results = []
    processing_status[session_id]["current_stage"] = "finalizing_results"
    
    for code_id in session_qr_history[session_id]:
        final_label = get_final_code_decision(session_id, code_id)
        
        if should_save_code_detection_final(session_id, code_id):
            detection_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            result = {
                "session_id": session_id,
                "qr_id": code_id,
                "defect_label": final_label,
                "time": detection_time
            }
            results.append(result)
    
    # Remove placeholder if products were found
    if products_found and results:
        remove_session_placeholder(session_id)
    
    total_time = time.time() - start_time
    total_min, total_sec = divmod(int(total_time), 60)
    
    print(f"Processing completed successfully!")
    print(f"Total processing time: {total_min:02d}:{total_sec:02d}")
    print(f"Total defect detections: {total_detections}")
    print(f"Total codes found: {total_qr_found}")
    print(f"Unique codes with final decisions (conf >= 0.5): {len(results)}")
    print(f"Output video saved to: {final_output_path}")
    
    # Update processing status
    processing_status[session_id]["status"] = "completed"
    processing_status[session_id]["progress"] = 100
    processing_status[session_id]["current_stage"] = "completed"
    processing_status[session_id]["total_defect_detections"] = total_detections
    processing_status[session_id]["total_qr_found"] = total_qr_found
    processing_status[session_id]["unique_qr_saved"] = len(results)
    processing_status[session_id]["output_video_path"] = final_output_path
    
    return final_output_path, results


def generate_unique_session_id():
    """Generate unique session ID"""
    if os.path.exists(CSV_PATH):
        try:
            df = pd.read_csv(CSV_PATH)
            existing_ids = set(df["session_id"].astype(str).tolist())
        except Exception:
            existing_ids = set()
    else:
        existing_ids = set()
    while True:
        new_id = str(uuid.uuid4())[:8]
        if new_id not in existing_ids:
            return new_id

def save_defect_results_to_csv(results: List[Dict[str, Any]]):
    """Save defect detection results to CSV"""
    if not results:
        print("No results to save to CSV")
        return
    
    csv_data = []
    for result in results:
        csv_data.append({
            'session_id': result['session_id'],
            'qr_id': result['qr_id'],
            'defect_label': result['defect_label'],
            'time': result['time']
        })
    
    df = pd.DataFrame(csv_data)
    
    # Load existing data if CSV exists
    if os.path.exists(CSV_PATH):
        try:
            existing_df = pd.read_csv(CSV_PATH)
            df = pd.concat([existing_df, df], ignore_index=True)
        except Exception as e:
            print(f"Error reading existing CSV: {e}, creating new file")
    
    # Ensure column order
    column_order = ['session_id', 'qr_id', 'defect_label', 'time']
    df = df[column_order]
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved {len(csv_data)} unique code records to {CSV_PATH}")

async def process_frame_realtime(frame: np.ndarray, session_id: str, frame_number: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Process single frame for real-time WebSocket detection with annotations"""
    
    # Stage 1: Defect Detection
    detections = detect_defects_in_frame(frame, confidence_threshold=0.25)
    
    # Start with the original frame for annotation
    annotated_frame = frame.copy()
    
    realtime_results = {
        'session_id': session_id,
        'frame_number': frame_number,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        'total_detections': len(detections),
        'qr_detections': []
    }
    
    if detections:
        # Process each defect detection
        for i, detection in enumerate(detections):
            detection_coords = detection['coordinates']
            defect_label = detection['defect_label']
            confidence = detection['confidence']
            
            # Stage 2: Crop the detected area
            crop = crop_detection_from_frame(frame, detection_coords)
            
            if crop is not None:
                # Stage 3: Check for QR code or barcode
                code_id = read_qr_or_barcode_from_crop(crop)
                
                if code_id is not None:
                    # QR code or barcode found
                    realtime_results['qr_detections'].append({
                        'qr_id': code_id,
                        'defect_label': defect_label,
                        'confidence': confidence,
                        'coordinates': detection_coords,
                        'detection_number': i + 1
                    })
                    
                    # Only track if confidence >= 0.5
                    if confidence >= 0.5:
                        track_code_detection_history(session_id, code_id, defect_label, frame_number)
                    
                    # Annotate frame with code data (only for code detections)
                    annotated_frame = annotate_frame_with_defect(
                        annotated_frame, detection, has_code=True, code_id=code_id
                    )
    
    return annotated_frame, realtime_results

def background_defect_processing(video_path: str, session_id: str):
    """Background task for defect-first video processing"""
    try:
        # Process video with defect-first pipeline
        annotated_video_path, results = process_defect_first_pipeline(video_path, session_id)
        
        # Save results to CSV
        if results:
            save_defect_results_to_csv(results)
        else:
            print("No high-confidence codes found in defect detections")
        
        processing_status[session_id]["video_path"] = annotated_video_path
        
    except Exception as e:
        print(f"Background processing error: {e}")
        processing_status[session_id]["status"] = "failed"
        processing_status[session_id]["error"] = str(e)
    finally:
        # Clean up temporary video file
        if os.path.exists(video_path):
            try:
                os.unlink(video_path)
            except Exception:
                pass

@app.websocket("/ws/realtime/{session_id}")
async def websocket_realtime_detection(websocket: WebSocket, session_id: str):
    """WebSocket endpoint for real-time defect detection"""
    
    await manager.connect(websocket, session_id)
    
    # Clean old videos before starting new real-time session
    clean_old_videos()
    
    # Create session placeholder as soon as WebSocket session starts
    create_session_placeholder(session_id)
    
    # Initialize session tracking
    session_qr_tracker[session_id] = set()
    session_qr_history[session_id] = {}
    frame_count = 0
    
    # List to store annotated frames for video saving
    annotated_frames = []
    
    # Track if any products were found (to decide whether to remove placeholder)
    products_found = False
    
    try:
        await websocket.send_text(json.dumps({
            'type': 'connection',
            'message': f'Connected to real-time detection session: {session_id}',
            'session_id': session_id
        }))
        
        while True:
            # Receive frame data from client
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message['type'] == 'frame':
                frame_count += 1
                
                try:
                    image_data = base64.b64decode(message['frame'])
                    nparr = np.frombuffer(image_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    
                    if frame is None:
                        await websocket.send_text(json.dumps({
                            'type': 'error',
                            'message': 'Invalid frame data'
                        }))
                        continue
                    
                    # Process frame for real-time detection
                    annotated_frame, results = await process_frame_realtime(frame, session_id, frame_count)
                    
                    # Check if any QR detections with high confidence were found
                    if results['qr_detections']:
                        high_conf_detections = [d for d in results['qr_detections'] if d['confidence'] >= 0.5]
                        if high_conf_detections and not products_found:
                            products_found = True
                    
                    # Store annotated frame for video saving
                    annotated_frames.append(annotated_frame.copy())
                    
                    # Encode annotated frame back to base64
                    _, buffer = cv2.imencode('.jpg', annotated_frame)
                    annotated_base64 = base64.b64encode(buffer).decode('utf-8')
                    
                    # Send results back to client
                    await websocket.send_text(json.dumps({
                        'type': 'detection_result',
                        'data': results,
                        'annotated_frame': annotated_base64
                    }))
                    
                except Exception as e:
                    await websocket.send_text(json.dumps({
                        'type': 'error',
                        'message': f'Frame processing error: {str(e)}'
                    }))
            
            elif message['type'] == 'finalize_session':
                # Client requests to finalize session and get final results
                final_results = []
                
                # Reset tracker to avoid duplicates
                session_qr_tracker[session_id] = set()
                
                # Process all QR codes in history
                for code_id in session_qr_history[session_id]:
                    # Get final decision using Mode (most frequent label)
                    final_label = get_final_code_decision(session_id, code_id)
                    
                    # Check if not already saved
                    if code_id not in session_qr_tracker[session_id]:
                        session_qr_tracker[session_id].add(code_id)
                        
                        detection_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        
                        result = {
                            "session_id": session_id,
                            "qr_id": code_id,
                            "defect_label": final_label,
                            "time": detection_time
                        }
                        final_results.append(result)
                
                # Save final results to CSV and remove placeholder if products found
                if final_results:
                    save_defect_results_to_csv(final_results)
                    if products_found:
                        remove_session_placeholder(session_id)
                    print(f"WebSocket session {session_id}: Saved {len(final_results)} QR results to CSV")
                else:
                    print(f"WebSocket session {session_id}: No results to save")
                
                # Save annotated frames as video
                video_path = None
                if annotated_frames:
                    try:
                        video_path = save_realtime_video(annotated_frames, session_id, fps=30)
                        print(f"Real-time video saved: {video_path}")
                    except Exception as e:
                        print(f"Error saving real-time video: {e}")
                        video_path = None
                
                # Debug information
                print(f"Session {session_id} Summary:")
                print(f"- Total frames processed: {frame_count}")
                print(f"- Frames saved to video: {len(annotated_frames)}")
                print(f"- Total QR codes in history: {len(session_qr_history[session_id])}")
                print(f"- Final results saved: {len(final_results)}")
                for result in final_results:
                    print(f"  * QR: {result['qr_id'][:8]}... -> {result['defect_label']}")
                
                # Send final summary to client
                await websocket.send_text(json.dumps({
                    'type': 'session_finalized',
                    'data': {
                        'session_id': session_id,
                        'total_frames_processed': frame_count,
                        'unique_qr_ids': len(final_results),
                        'defective_count': len([r for r in final_results if r['defect_label'] == 'defective']),
                        'non_defective_count': len([r for r in final_results if r['defect_label'] == 'not defective']),
                        'final_results': final_results,
                        'video_saved': video_path is not None,
                        'video_url': f"/download-video/{session_id}" if video_path else None
                    }
                }))
                break
            
            elif message['type'] == 'ping':
                await websocket.send_text(json.dumps({
                    'type': 'pong',
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }))
                
    except WebSocketDisconnect:
        print(f"WebSocket disconnected for session: {session_id}")
    except Exception as e:
        print(f"WebSocket error for session {session_id}: {e}")
        try:
            await websocket.send_text(json.dumps({
                'type': 'error',
                'message': f'Session error: {str(e)}'
            }))
        except:
            pass
    finally:
        manager.disconnect(websocket, session_id)
        # Clean up session data
        if session_id in session_qr_tracker:
            del session_qr_tracker[session_id]
        if session_id in session_qr_history:
            del session_qr_history[session_id]

@app.post("/process-defect-video/")
async def process_defect_video(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Process video file with defect-first pipeline"""
    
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
    
    try:
        video_contents = await file.read()
        
        if len(video_contents) == 0:
            return JSONResponse(content={"error": "Empty video file uploaded"}, status_code=400)
        
        max_file_size = 200 * 1024 * 1024  # 200MB
        if len(video_contents) > max_file_size:
            return JSONResponse(content={"error": "Video file too large. Max size: 200MB"}, status_code=400)
        
        # Save video to temporary file
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_file:
            temp_video_path = tmp_file.name
            tmp_file.write(video_contents)
        
        session_id = str(uuid.uuid4())[:8]
        
        # Create session placeholder as soon as video processing starts
        create_session_placeholder(session_id)
        
        # Initialize processing status
        processing_status[session_id] = {
            "status": "queued",
            "progress": 0,
            "current_stage": "queued",
            "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Add background task
        background_tasks.add_task(background_defect_processing, temp_video_path, session_id)
        
        return JSONResponse(content={
            "session_id": session_id,
            "status": "queued",
            "message": "Defect-first video processing started. Use /processing-status/{session_id} to track progress."
        })
        
    except Exception as e:
        return JSONResponse(content={"error": f"Video processing failed: {str(e)}"}, status_code=500)

@app.get("/processing-status/{session_id}")
async def get_processing_status(session_id: str):
    """Get processing status for a session"""
    if session_id not in processing_status:
        return JSONResponse(content={"error": "Session not found"}, status_code=404)
    
    status_info = processing_status[session_id].copy()
    
    # Add download URL if completed
    if status_info["status"] == "completed":
        status_info["video_url"] = f"/download-video/{session_id}"
        status_info["results_url"] = f"/session-details/{session_id}"
    
    return JSONResponse(content=status_info)

@app.get("/download-video/{session_id}")
async def download_video(session_id: str):
    """Download the processed video"""
    try:
        if session_id not in processing_status:
            return JSONResponse(content={"error": "Session not found"}, status_code=404)
        
        if processing_status[session_id]["status"] != "completed":
            return JSONResponse(content={"error": "Video processing not completed yet"}, status_code=400)
        
        # Check for different possible video file names/extensions
        possible_files = [
            f"{session_id}_defect_annotated.mp4",
            f"{session_id}_defect_annotated.avi",
            f"{session_id}_realtime_annotated.mp4",
            f"{session_id}_realtime_annotated.avi"
        ]
        
        video_path = None
        for filename in possible_files:
            test_path = os.path.join(VIDEO_RESULTS_FOLDER, filename)
            if os.path.exists(test_path):
                video_path = test_path
                break
        
        if not video_path:
            return JSONResponse(content={"error": "Video not found"}, status_code=404)

        return FileResponse(
            video_path,
            media_type="video/mp4",
            filename=os.path.basename(video_path)
        )
    except Exception as e:
        return JSONResponse(content={"error": f"Failed to serve video: {str(e)}"}, status_code=500)

@app.get("/session-details/{session_id}")
async def get_session_details(session_id: str):
    """Get complete session details with QR detection results"""
    try:
        if len(session_id) != 8:
            return JSONResponse(content={"error": "Invalid session ID format"}, status_code=400)
        
        if not os.path.exists(CSV_PATH):
            return JSONResponse(content={"error": "No data found"}, status_code=404)
        
        df = pd.read_csv(CSV_PATH)
        session_data = df[df['session_id'] == session_id]
        
        if len(session_data) == 0:
            return JSONResponse(content={"error": f"Session not found: {session_id}"}, status_code=404)
        
        # Check if this is a placeholder session (no actual products detected)
        has_products = not (session_data['qr_id'].isna().all() or (session_data['qr_id'] == '').all())
        
        if not has_products:
            # Return zero counts for sessions with no detected products
            return JSONResponse(content={
                "session_id": session_id,
                "video_name": f"{session_id}_no_products_detected",
                "total_products": 0,
                "defective_count": 0,
                "non_defective_count": 0,
                "defective_products": []
            })
        
        # Filter out placeholder rows (where qr_id is null/empty) for actual product counting
        actual_products = session_data[session_data['qr_id'].notna() & (session_data['qr_id'] != '')]
        
        # Calculate counts
        defective_count = len(actual_products[actual_products['defect_label'] == 'defective'])
        non_defective_count = len(actual_products[actual_products['defect_label'] == 'not defective'])
        total_products = len(actual_products)
        
        # Find the video file
        possible_files = [
            f"{session_id}_defect_annotated.mp4",
            f"{session_id}_defect_annotated.avi",
            f"{session_id}_realtime_annotated.mp4",
            f"{session_id}_realtime_annotated.avi"
        ]
        
        video_name = None
        for filename in possible_files:
            if os.path.exists(os.path.join(VIDEO_RESULTS_FOLDER, filename)):
                video_name = filename
                break
        
        if not video_name:
            video_name = f"{session_id}_video_not_found"
        
        # Get defective product details only
        defective_products = []
        defective_data = actual_products[actual_products['defect_label'] == 'defective']
        
        for _, row in defective_data.iterrows():
            defective_products.append({
                "id": row['qr_id'],
                "detected_at": row['time']
            })
        
        return JSONResponse(content={
            "session_id": session_id,
            "video_name": video_name,
            "total_products": total_products,
            "defective_count": defective_count,
            "non_defective_count": non_defective_count,
            "defective_products": defective_products
        })
        
    except Exception as e:
        return JSONResponse(content={"error": f"Error retrieving session details: {str(e)}"}, status_code=500)

@app.get("/download-csv/{session_id}")
async def download_session_csv(session_id: str):
    """Download CSV file with session-specific QR detections"""
    try:
        if len(session_id) != 8:
            return JSONResponse(content={"error": "Invalid session ID format"}, status_code=400)
        
        if not os.path.exists(CSV_PATH):
            return JSONResponse(content={"error": "No data found"}, status_code=404)
        
        # Filter CSV for specific session
        df = pd.read_csv(CSV_PATH)
        session_data = df[df['session_id'] == session_id]
        
        if len(session_data) == 0:
            return JSONResponse(content={"error": f"No data found for session: {session_id}"}, status_code=404)
        
        # Create temporary CSV file for this session
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as tmp_file:
            session_data.to_csv(tmp_file.name, index=False)
            temp_csv_path = tmp_file.name
        
        return FileResponse(
            temp_csv_path,
            media_type="text/csv",
            filename=f"{session_id}_defect_detections.csv"
        )
        
    except Exception as e:
        return JSONResponse(content={"error": f"Failed to serve CSV: {str(e)}"}, status_code=500)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "pipeline": "defect-first",
        "models_loaded": {
            "defect_detection": defect_detection_model is not None
        }
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
