import asyncio
import websockets
import cv2
import base64
import json
import numpy as np
import uuid

# Server Configuration
SERVER_HOST = "20.51.117.96"
SERVER_PORT = 8000

def generate_session_id():
    """Generate unique session ID"""
    return str(uuid.uuid4())[:8]

async def defect_detection_client():
    """WebSocket client for real-time defect detection"""
    
    # Generate unique session ID
    session_id = generate_session_id()
    SERVER_URL = f"ws://{SERVER_HOST}:{SERVER_PORT}/ws/realtime/{session_id}"
    
    print(f"Connecting to server with session ID: {session_id}")
    
    try:
        async with websockets.connect(SERVER_URL) as websocket:
            print("Connected to FastAPI WebSocket server")

            # Open laptop camera
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                print("Error: Could not open camera")
                return
            
            # Set camera properties for better performance
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            frame_count = 0
            total_detections = 0
            total_qr_found = 0
            
            print("Starting real-time defect detection...")
            print("Press 'q' to quit and finalize session")
            print("-" * 50)

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame from camera")
                    break

                frame_count += 1
                
                # Compress frame to JPG and convert to base64
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                frame_base64 = base64.b64encode(buffer).decode('utf-8')

                # Send frame to server
                message = {
                    "type": "frame",
                    "frame": frame_base64
                }
                
                try:
                    await websocket.send(json.dumps(message))
                    
                    # Receive response from server
                    response = await websocket.recv()
                    data = json.loads(response)

                    if data["type"] == "detection_result":
                        detection_data = data["data"]
                        total_detections += detection_data["total_detections"]
                        
                        # Display detection info
                        if detection_data["qr_detections"]:
                            total_qr_found += len(detection_data["qr_detections"])
                            print(f"Frame {frame_count}: Found {len(detection_data['qr_detections'])} QR/Barcode detections")
                            
                            for qr_det in detection_data["qr_detections"]:
                                print(f"  - QR ID: {qr_det['qr_id'][:10]}... | "
                                      f"Label: {qr_det['defect_label']} | "
                                      f"Confidence: {qr_det['confidence']:.2f}")

                        # Display annotated frame from server
                        if "annotated_frame" in data:
                            annotated_base64 = data["annotated_frame"]
                            annotated_bytes = base64.b64decode(annotated_base64)
                            annotated_array = cv2.imdecode(
                                np.frombuffer(annotated_bytes, np.uint8),
                                cv2.IMREAD_COLOR
                            )
                            
                            # Add frame info overlay
                            cv2.putText(annotated_array, f"Frame: {frame_count}", 
                                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            cv2.putText(annotated_array, f"Session: {session_id}", 
                                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            cv2.putText(annotated_array, f"QR Found: {total_qr_found}", 
                                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            
                            cv2.imshow("Defect Detection - Annotated Feed", annotated_array)

                    elif data["type"] == "connection":
                        print(f"Server message: {data['message']}")
                        
                    elif data["type"] == "error":
                        print(f"Server error: {data['message']}")

                except websockets.exceptions.ConnectionClosed:
                    print("WebSocket connection closed")
                    break
                except Exception as e:
                    print(f"Error during communication: {e}")
                    continue

                # Check for quit command
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("\nQuitting and finalizing session...")
                    break

            # Finalize session when done
            print("Finalizing session and saving results to CSV...")
            
            try:
                await websocket.send(json.dumps({"type": "finalize_session"}))
                
                # Wait for final summary
                summary_response = await websocket.recv()
                summary_data = json.loads(summary_response)
                
                if summary_data["type"] == "session_finalized":
                    final_data = summary_data["data"]
                    
                    print("\n" + "="*60)
                    print("SESSION SUMMARY")
                    print("="*60)
                    print(f"Session ID: {final_data['session_id']}")
                    print(f"Total frames processed: {final_data['total_frames_processed']}")
                    print(f"Unique QR codes saved: {final_data['unique_qr_ids']}")
                    print(f"Defective products: {final_data['defective_count']}")
                    print(f"Non-defective products: {final_data['non_defective_count']}")
                    
                    if final_data['final_results']:
                        print("\nFinal Results (saved to CSV):")
                        for result in final_data['final_results']:
                            print(f"  - QR: {result['qr_id'][:10]}... -> {result['defect_label']}")
                    else:
                        print("\nNo results were saved to CSV")
                    
                    print("="*60)
                    
            except Exception as e:
                print(f"Error during session finalization: {e}")

            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("Camera released and windows closed")

    except (OSError, websockets.exceptions.InvalidStatus) as e:
        print(f"Error: Could not connect to server at {SERVER_URL}")
        print(f"Reason: {e}")
        print("Make sure the FastAPI server is running and URL is correct")
    except Exception as e:
        print(f"Unexpected error: {e}")

async def test_connection():
    """Test connection to server without camera"""
    session_id = generate_session_id()
    SERVER_URL = f"ws://{SERVER_HOST}:{SERVER_PORT}/ws/realtime/{session_id}"
    
    try:
        async with websockets.connect(SERVER_URL) as websocket:
            print("Connection test successful!")
            
            # Send ping
            await websocket.send(json.dumps({"type": "ping"}))
            response = await websocket.recv()
            data = json.loads(response)
            
            if data["type"] == "pong":
                print(f"Server responded with pong at: {data['timestamp']}")
            
    except Exception as e:
        print(f"Connection test failed: {e}")

def main():
    """Main function with options"""
    print("WebSocket Client for Defect Detection")
    print("-" * 40)
    print("1. Start real-time detection")
    print("2. Test connection only")
    print("3. Exit")
    
    choice = input("Select option (1-3): ").strip()
    
    if choice == "1":
        print(f"Starting real-time detection...")
        print(f"Server: {SERVER_HOST}:{SERVER_PORT}")
        asyncio.run(defect_detection_client())
    elif choice == "2":
        print("Testing connection...")
        asyncio.run(test_connection())
    elif choice == "3":
        print("Goodbye!")
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()
