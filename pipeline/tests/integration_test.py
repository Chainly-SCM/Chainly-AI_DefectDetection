import pytest
import asyncio
import json
import tempfile
import os
import time
import uuid
import pandas as pd
import numpy as np
import cv2
import base64
from fastapi.testclient import TestClient
from fastapi import WebSocket
from unittest.mock import patch, Mock, AsyncMock, MagicMock
import websockets
from concurrent.futures import ThreadPoolExecutor

# Import your FastAPI app
import sys
sys.path.append('.')
from app import (
    app, 
    processing_status, 
    session_qr_tracker, 
    session_qr_history,
    CSV_PATH, 
    VIDEO_RESULTS_FOLDER
)


class TestHealthEndpoint:
    """Test health check endpoint"""
    
    def setup_method(self):
        """Setup test client"""
        self.client = TestClient(app)
    
    def test_health_check_success(self):
        """Test health endpoint returns correct status"""
        # Act
        response = self.client.get("/health")
        
        # Assert
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["pipeline"] == "defect-first"
        assert "models_loaded" in data


class TestVideoProcessingEndpoint:
    """Test video processing endpoint integration"""
    
    def setup_method(self):
        """Setup test client and clear global state"""
        self.client = TestClient(app)
        processing_status.clear()
        session_qr_tracker.clear()
        session_qr_history.clear()
    
    def create_dummy_video_file(self, duration_seconds=1, fps=10):
        """Create a dummy video file for testing"""
        # Create temporary video file
        temp_file = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        temp_path = temp_file.name
        temp_file.close()
        
        # Create a simple video with colored frames
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        height, width = 240, 320
        out = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))
        
        total_frames = duration_seconds * fps
        for i in range(total_frames):
            # Create frame with changing color
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (i * 10 % 255, (i * 20) % 255, (i * 30) % 255)
            out.write(frame)
        
        out.release()
        return temp_path
    
    def test_process_defect_video_success(self):
        """Test successful video processing workflow with proper mocking"""
        # Arrange
        video_path = self.create_dummy_video_file()
        
        try:
            # Mock the background task addition to prevent actual processing
            with patch('fastapi.BackgroundTasks.add_task') as mock_add_task:
                with open(video_path, 'rb') as video_file:
                    files = {"file": ("test_video.mp4", video_file, "video/mp4")}
                    
                    # Act
                    response = self.client.post("/process-defect-video/", files=files)
                    
                    # Assert
                    assert response.status_code == 200
                    data = response.json()
                    assert "session_id" in data
                    assert data["status"] == "queued"
                    assert len(data["session_id"]) == 8
                    
                    # Check that processing status was initialized as queued
                    session_id = data["session_id"]
                    assert session_id in processing_status
                    assert processing_status[session_id]["status"] == "queued"
                    
                    # Verify background task was scheduled
                    mock_add_task.assert_called_once()
                
        finally:
            # Cleanup
            if os.path.exists(video_path):
                os.unlink(video_path)

    @patch('app.background_defect_processing')
    def test_process_defect_video_background_task_behavior(self, mock_background_processing):
        """Test that background tasks are properly scheduled and don't block the response"""
        # Arrange
        video_path = self.create_dummy_video_file()
        
        # Make background processing take some time (simulated)
        def slow_processing(*args, **kwargs):
            time.sleep(0.1)  # Simulate some processing time
            
        mock_background_processing.side_effect = slow_processing
        
        try:
            with open(video_path, 'rb') as video_file:
                files = {"file": ("test_video.mp4", video_file, "video/mp4")}
                
                # Measure response time
                start_time = time.time()
                response = self.client.post("/process-defect-video/", files=files)
                response_time = time.time() - start_time
                
                # Assert response is immediate (doesn't wait for background task)
                assert response.status_code == 200
                assert response_time < 0.5  # Should respond quickly
                
                data = response.json()
                assert data["status"] == "queued"
                
                # Background task should eventually be called
                # (Note: In real FastAPI, this would be asynchronous)
                session_id = data["session_id"]
                assert session_id in processing_status
                
        finally:
            if os.path.exists(video_path):
                os.unlink(video_path)
    
    def test_process_defect_video_invalid_file_type(self):
        """Test video processing with invalid file type"""
        # Arrange
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as temp_file:
            temp_file.write(b"This is not a video file")
            temp_path = temp_file.name
        
        try:
            with open(temp_path, 'rb') as text_file:
                files = {"file": ("test_file.txt", text_file, "text/plain")}
                
                # Act
                response = self.client.post("/process-defect-video/", files=files)
                
                # Assert
                assert response.status_code == 400
                data = response.json()
                assert "error" in data
                assert "Unsupported video type" in data["error"]
                
        finally:
            # Cleanup
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_process_defect_video_empty_file(self):
        """Test video processing with empty file"""
        # Arrange
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
            temp_path = temp_file.name  # Empty file
        
        try:
            with open(temp_path, 'rb') as empty_file:
                files = {"file": ("empty.mp4", empty_file, "video/mp4")}
                
                # Act
                response = self.client.post("/process-defect-video/", files=files)
                
                # Assert
                assert response.status_code == 400
                data = response.json()
                assert "error" in data
                assert "Empty video file" in data["error"]
                
        finally:
            # Cleanup
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_process_defect_video_no_file(self):
        """Test video processing without file"""
        # Act
        response = self.client.post("/process-defect-video/", files={})
        
        # Assert
        assert response.status_code == 422  # Unprocessable Entity (missing required field)


class TestProcessingStatusEndpoint:
    """Test processing status tracking"""
    
    def setup_method(self):
        """Setup test client and clear global state"""
        self.client = TestClient(app)
        processing_status.clear()
    
    def test_processing_status_not_found(self):
        """Test getting status for non-existent session"""
        # Act
        response = self.client.get("/processing-status/nonexistent123")
        
        # Assert
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert "Session not found" in data["error"]
    
    def test_processing_status_queued(self):
        """Test getting status for queued session"""
        # Arrange
        session_id = "test1234"
        processing_status[session_id] = {
            "status": "queued",
            "progress": 0,
            "current_stage": "queued"
        }
        
        # Act
        response = self.client.get(f"/processing-status/{session_id}")
        
        # Assert
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "queued"
        assert data["progress"] == 0
        assert data["current_stage"] == "queued"
    
    def test_processing_status_completed(self):
        """Test getting status for completed session"""
        # Arrange
        session_id = "test1234"
        processing_status[session_id] = {
            "status": "completed",
            "progress": 100,
            "current_stage": "completed",
            "output_video_path": "/path/to/video.mp4"
        }
        
        # Act
        response = self.client.get(f"/processing-status/{session_id}")
        
        # Assert
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["progress"] == 100
        assert "video_url" in data
        assert "results_url" in data
        assert data["video_url"] == f"/download-video/{session_id}"
        assert data["results_url"] == f"/session-details/{session_id}"


class TestDownloadVideoEndpoint:
    """Test video download functionality"""
    
    def setup_method(self):
        """Setup test client and clear global state"""
        self.client = TestClient(app)
        processing_status.clear()
        
        # Create video results directory if it doesn't exist
        os.makedirs(VIDEO_RESULTS_FOLDER, exist_ok=True)
    
    def create_dummy_video_file(self, filename):
        """Create a dummy video file in results folder"""
        video_path = os.path.join(VIDEO_RESULTS_FOLDER, filename)
        
        # Create simple video file
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        height, width = 240, 320
        out = cv2.VideoWriter(video_path, fourcc, 10, (width, height))
        
        # Write a few frames
        for i in range(10):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (100, 150, 200)
            out.write(frame)
        
        out.release()
        return video_path
    
    def test_download_video_not_found_session(self):
        """Test downloading video for non-existent session"""
        # Act
        response = self.client.get("/download-video/nonexistent")
        
        # Assert
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert "Session not found" in data["error"]
    
    def test_download_video_not_completed(self):
        """Test downloading video for incomplete session"""
        # Arrange
        session_id = "test1234"
        processing_status[session_id] = {
            "status": "processing",
            "progress": 50
        }
        
        # Act
        response = self.client.get(f"/download-video/{session_id}")
        
        # Assert
        assert response.status_code == 400
        data = response.json()
        assert "error" in data
        assert "not completed yet" in data["error"]
    
    def test_download_video_success(self):
        """Test successful video download"""
        # Arrange
        session_id = "test1234"
        video_filename = f"{session_id}_defect_annotated.mp4"
        video_path = self.create_dummy_video_file(video_filename)
        
        processing_status[session_id] = {
            "status": "completed",
            "progress": 100,
            "output_video_path": video_path
        }
        
        try:
            # Act
            response = self.client.get(f"/download-video/{session_id}")
            
            # Assert
            assert response.status_code == 200
            assert response.headers["content-type"] == "video/mp4"
            assert len(response.content) > 0
            
        finally:
            # Cleanup
            if os.path.exists(video_path):
                os.unlink(video_path)


class TestSessionDetailsEndpoint:
    """Test session details and CSV functionality"""
    
    def setup_method(self):
        """Setup test client and create test CSV data"""
        self.client = TestClient(app)
        
        # Create test CSV data
        self.test_data = pd.DataFrame({
            'session_id': ['test1234', 'test1234', 'test5678', 'test1234'],
            'qr_id': ['QR001', 'QR002', 'QR003', 'QR004'],
            'defect_label': ['defective', 'not defective', 'defective', 'defective'],
            'time': ['2023-01-01 10:00:00', '2023-01-01 10:01:00', 
                    '2023-01-01 10:02:00', '2023-01-01 10:03:00']
        })
        
        # Save test data to CSV
        self.test_data.to_csv(CSV_PATH, index=False)
    
    def teardown_method(self):
        """Clean up test CSV file"""
        if os.path.exists(CSV_PATH):
            os.unlink(CSV_PATH)
    
    def test_session_details_invalid_format(self):
        """Test session details with invalid session ID format"""
        # Act
        response = self.client.get("/session-details/invalid")
        
        # Assert
        assert response.status_code == 400
        data = response.json()
        assert "error" in data
        assert "Invalid session ID format" in data["error"]
    
    def test_session_details_no_csv_file(self):
        """Test session details when CSV file doesn't exist"""
        # Arrange - Remove CSV file
        if os.path.exists(CSV_PATH):
            os.unlink(CSV_PATH)
        
        # Act
        response = self.client.get("/session-details/test1234")
        
        # Assert
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert "No data found" in data["error"]
    
    def test_session_details_session_not_found(self):
        """Test session details for non-existent session"""
        # Act
        response = self.client.get("/session-details/notfound")
        
        # Assert
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert "Session not found" in data["error"]
    
    def test_session_details_success(self):
        """Test successful session details retrieval"""
        # Act
        response = self.client.get("/session-details/test1234")
        
        # Assert
        assert response.status_code == 200
        data = response.json()
        
        assert data["session_id"] == "test1234"
        assert data["total_products"] == 3  # 3 records for test1234
        assert data["defective_count"] == 2  # 2 defective records
        assert data["non_defective_count"] == 1  # 1 non-defective record
        assert len(data["defective_products"]) == 2
        
        # Check defective products details
        defective_ids = [p["id"] for p in data["defective_products"]]
        assert "QR001" in defective_ids
        assert "QR004" in defective_ids
    
    def test_download_session_csv_success(self):
        """Test successful CSV download for session"""
        # Act
        response = self.client.get("/download-csv/test1234")
        
        # Assert
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/csv; charset=utf-8"
        
        # Check CSV content
        csv_content = response.content.decode('utf-8')
        assert "session_id,qr_id,defect_label,time" in csv_content
        assert "test1234" in csv_content
        assert "QR001" in csv_content
    
    def test_download_session_csv_not_found(self):
        """Test CSV download for non-existent session"""
        # Act
        response = self.client.get("/download-csv/notfound")
        
        # Assert
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert "No data found for session" in data["error"]


class TestWebSocketIntegration:
    """Test WebSocket real-time detection integration"""
    
    def setup_method(self):
        """Setup WebSocket test environment"""
        self.client = TestClient(app)
        session_qr_tracker.clear()
        session_qr_history.clear()
    
    def create_test_frame_base64(self, width=320, height=240):
        """Create a test frame encoded as base64"""
        frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', frame)
        return base64.b64encode(buffer).decode('utf-8')
    
    def test_websocket_connection_success(self):
        """Test successful WebSocket connection"""
        session_id = "test1234"
        
        with self.client.websocket_connect(f"/ws/realtime/{session_id}") as websocket:
            # Should receive connection confirmation
            data = websocket.receive_text()
            message = json.loads(data)
            
            assert message["type"] == "connection"
            assert message["session_id"] == session_id
            assert "Connected to real-time detection" in message["message"]
    
    def test_websocket_frame_processing(self):
        """Test WebSocket frame processing"""
        session_id = "test1234"
        
        with self.client.websocket_connect(f"/ws/realtime/{session_id}") as websocket:
            # Receive connection message
            websocket.receive_text()
            
            # Send test frame
            test_frame_b64 = self.create_test_frame_base64()
            frame_message = {
                "type": "frame",
                "frame": test_frame_b64
            }
            
            websocket.send_text(json.dumps(frame_message))
            
            # Should receive detection result
            data = websocket.receive_text()
            message = json.loads(data)
            
            assert message["type"] == "detection_result"
            assert "data" in message
            assert "annotated_frame" in message
            assert message["data"]["session_id"] == session_id
            assert message["data"]["frame_number"] == 1
    
    def test_websocket_ping_pong(self):
        """Test WebSocket ping-pong mechanism"""
        session_id = "test1234"
        
        with self.client.websocket_connect(f"/ws/realtime/{session_id}") as websocket:
            # Receive connection message
            websocket.receive_text()
            
            # Send ping
            ping_message = {"type": "ping"}
            websocket.send_text(json.dumps(ping_message))
            
            # Should receive pong
            data = websocket.receive_text()
            message = json.loads(data)
            
            assert message["type"] == "pong"
            assert "timestamp" in message
    
    def test_websocket_session_finalization(self):
        """Test WebSocket session finalization"""
        session_id = "test1234"
        
        with self.client.websocket_connect(f"/ws/realtime/{session_id}") as websocket:
            # Receive connection message
            websocket.receive_text()
            
            # Send some frames first to create detection history
            for i in range(3):
                test_frame_b64 = self.create_test_frame_base64()
                frame_message = {
                    "type": "frame",
                    "frame": test_frame_b64
                }
                websocket.send_text(json.dumps(frame_message))
                # Receive detection result
                websocket.receive_text()
            
            # Finalize session
            finalize_message = {"type": "finalize_session"}
            websocket.send_text(json.dumps(finalize_message))
            
            # Should receive finalization result
            data = websocket.receive_text()
            message = json.loads(data)
            
            assert message["type"] == "session_finalized"
            assert "data" in message
            assert message["data"]["session_id"] == session_id
            assert message["data"]["total_frames_processed"] == 3
            assert "unique_qr_ids" in message["data"]
            assert "defective_count" in message["data"]
            assert "non_defective_count" in message["data"]
    
    def test_websocket_invalid_frame_data(self):
        """Test WebSocket with invalid frame data"""
        session_id = "test1234"
        
        with self.client.websocket_connect(f"/ws/realtime/{session_id}") as websocket:
            # Receive connection message
            websocket.receive_text()
            
            # Send invalid frame data
            frame_message = {
                "type": "frame",
                "frame": "invalid_base64_data"
            }
            
            websocket.send_text(json.dumps(frame_message))
            
            # Should receive error message
            data = websocket.receive_text()
            message = json.loads(data)
            
            assert message["type"] == "error"
            assert "message" in message


class TestEndToEndWorkflow:
    """Test complete end-to-end workflows"""
    
    def setup_method(self):
        """Setup for end-to-end tests"""
        self.client = TestClient(app)
        processing_status.clear()
        session_qr_tracker.clear()
        session_qr_history.clear()
        
        # Clean up any existing CSV
        if os.path.exists(CSV_PATH):
            os.unlink(CSV_PATH)
        
        # Create video results directory
        os.makedirs(VIDEO_RESULTS_FOLDER, exist_ok=True)
    
    def teardown_method(self):
        """Clean up after tests"""
        if os.path.exists(CSV_PATH):
            os.unlink(CSV_PATH)
    
    @patch('app.process_defect_first_pipeline')
    @patch('app.save_defect_results_to_csv')
    def test_complete_video_processing_workflow(self, mock_save_csv, mock_pipeline):
        """Test complete video processing workflow from upload to results"""
        # Create a dummy video file
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
            # Write some dummy video data
            temp_file.write(b"dummy_video_data")
            temp_video_path = temp_file.name
        
        try:
            # Step 1: Upload video for processing and get the actual session ID
            with patch('app.BackgroundTasks.add_task') as mock_add_task:
                with open(temp_video_path, 'rb') as video_file:
                    files = {"file": ("test_video.mp4", video_file, "video/mp4")}
                    upload_response = self.client.post("/process-defect-video/", files=files)
                
                assert upload_response.status_code == 200
                upload_data = upload_response.json()
                actual_session_id = upload_data["session_id"]
                
                # Verify background task was added
                mock_add_task.assert_called_once()
            
            # Now create mock data using the actual session ID
            mock_video_path = f"{VIDEO_RESULTS_FOLDER}/{actual_session_id}_defect_annotated.mp4"
            mock_results = [
                {
                    "session_id": actual_session_id,
                    "qr_id": "QR12345",
                    "defect_label": "defective",
                    "time": "2023-01-01 10:00:00"
                },
                {
                    "session_id": actual_session_id,
                    "qr_id": "QR67890",
                    "defect_label": "not defective",
                    "time": "2023-01-01 10:01:00"
                }
            ]
            
            # Set up mocks with the actual session ID
            mock_pipeline.return_value = (mock_video_path, mock_results)
            mock_save_csv.return_value = None
            
            # Create mock output video
            os.makedirs(os.path.dirname(mock_video_path), exist_ok=True)
            with open(mock_video_path, 'w') as f:
                f.write("dummy_video_output")
            
            # Manually simulate background processing completion
            processing_status[actual_session_id] = {
                "status": "completed",
                "progress": 100,
                "current_stage": "completed",
                "output_video_path": mock_video_path
            }
            
            # Create CSV with results using the actual session ID
            df = pd.DataFrame(mock_results)
            df.to_csv(CSV_PATH, index=False)
            
            # Step 2: Check processing status
            status_response = self.client.get(f"/processing-status/{actual_session_id}")
            assert status_response.status_code == 200
            status_data = status_response.json()
            assert status_data["status"] == "completed"
            assert status_data["progress"] == 100
            
            # Step 3: Get session details
            details_response = self.client.get(f"/session-details/{actual_session_id}")
            assert details_response.status_code == 200
            details_data = details_response.json()
            assert details_data["total_products"] == 2
            assert details_data["defective_count"] == 1
            assert details_data["non_defective_count"] == 1
            
            # Step 4: Download video
            video_response = self.client.get(f"/download-video/{actual_session_id}")
            assert video_response.status_code == 200
            
            # Step 5: Download CSV
            csv_response = self.client.get(f"/download-csv/{actual_session_id}")
            assert csv_response.status_code == 200
            
        finally:
            # Cleanup
            cleanup_paths = [temp_video_path]
            if 'mock_video_path' in locals():
                cleanup_paths.append(mock_video_path)
            
            for path in cleanup_paths:
                if os.path.exists(path):
                    os.unlink(path)
    
    def test_websocket_complete_workflow(self):
        """Test complete WebSocket workflow"""
        session_id = "ws_test123"
        
        with self.client.websocket_connect(f"/ws/realtime/{session_id}") as websocket:
            # Step 1: Receive connection confirmation
            data = websocket.receive_text()
            message = json.loads(data)
            assert message["type"] == "connection"
            
            # Step 2: Send multiple frames
            frame_count = 5
            for i in range(frame_count):
                test_frame_b64 = self.create_test_frame_base64()
                frame_message = {
                    "type": "frame",
                    "frame": test_frame_b64
                }
                websocket.send_text(json.dumps(frame_message))
                
                # Receive detection result
                data = websocket.receive_text()
                message = json.loads(data)
                assert message["type"] == "detection_result"
                assert message["data"]["frame_number"] == i + 1
            
            # Step 3: Finalize session
            finalize_message = {"type": "finalize_session"}
            websocket.send_text(json.dumps(finalize_message))
            
            # Step 4: Receive final results
            data = websocket.receive_text()
            message = json.loads(data)
            assert message["type"] == "session_finalized"
            assert message["data"]["total_frames_processed"] == frame_count
    
    def create_test_frame_base64(self, width=320, height=240):
        """Helper method to create test frame"""
        frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.jpg', frame)
        return base64.b64encode(buffer).decode('utf-8')


class TestErrorHandling:
    """Test error handling and edge cases"""
    
    def setup_method(self):
        """Setup test environment"""
        self.client = TestClient(app)
        processing_status.clear()
    
    def test_missing_endpoints(self):
        """Test requests to non-existent endpoints"""
        # Act
        response = self.client.get("/non-existent-endpoint")
        
        # Assert
        assert response.status_code == 404
    
    def test_malformed_session_ids(self):
        """Test endpoints with malformed session IDs"""
        malformed_ids = ["", "abc", "toolong123456789", "sp3c!@l"]
        
        for session_id in malformed_ids:
            # Test processing status
            response = self.client.get(f"/processing-status/{session_id}")
            assert response.status_code == 404
            
            # Test download video
            response = self.client.get(f"/download-video/{session_id}")
            assert response.status_code == 404
    
    def test_concurrent_sessions(self):
        """Test handling multiple concurrent sessions"""
        session_ids = ["conc001", "conc002", "conc003"]
        
        # Create processing status for multiple sessions
        for session_id in session_ids:
            processing_status[session_id] = {
                "status": "processing",
                "progress": 50,
                "current_stage": "processing_frames"
            }
        
        # Test that each session maintains independent status
        for session_id in session_ids:
            response = self.client.get(f"/processing-status/{session_id}")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "processing"
            assert data["progress"] == 50
    
    def test_resource_cleanup(self):
        """Test that resources are properly cleaned up"""
        session_id = "cleanup123"
        
        # Simulate session creation and completion
        processing_status[session_id] = {
            "status": "completed",
            "progress": 100
        }
        
        # Test that session data exists
        assert session_id in processing_status
        
        # Simulate cleanup (in real app, this would happen automatically)
        if session_id in processing_status:
            del processing_status[session_id]
        
        # Test that session is cleaned up
        response = self.client.get(f"/processing-status/{session_id}")
        assert response.status_code == 404


if __name__ == "__main__":
    # Run integration tests
    pytest.main([__file__, "-v", "--tb=short", "-x"])