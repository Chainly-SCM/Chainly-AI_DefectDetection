import pytest
import numpy as np
import cv2
import tempfile
import os
import json
import uuid
from unittest.mock import Mock, patch, MagicMock
from PIL import Image
import pandas as pd
from datetime import datetime

# Import functions from your main app
import sys
sys.path.append('.')
from app import (
    detect_defects_in_frame,
    crop_detection_from_frame,
    read_qr_or_barcode_from_crop,
    annotate_frame_with_defect,
    track_code_detection_history,
    get_final_code_decision,
    should_save_code_detection_final,
    clean_old_videos,
    generate_unique_session_id,
    save_defect_results_to_csv,
    session_qr_tracker,
    session_qr_history,
    CSV_PATH,
    VIDEO_RESULTS_FOLDER
)


class TestDefectDetection:
    """Test defect detection functionality"""
    
    @patch('app.defect_detection_model')
    def test_detect_defects_in_frame_success(self, mock_model):
        """Test successful defect detection in frame"""
        # Arrange
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Mock YOLO results
        mock_box = Mock()
        mock_box.xyxy = [Mock()]
        mock_box.xyxy[0].cpu.return_value.numpy.return_value = [100, 100, 200, 200]
        mock_box.conf = [Mock()]
        mock_box.conf[0].cpu.return_value.numpy.return_value = 0.85
        mock_box.cls = [Mock()]
        mock_box.cls[0].cpu.return_value.numpy.return_value = 0
        
        mock_result = Mock()
        mock_result.boxes = [mock_box]
        mock_model.predict.return_value = [mock_result]
        
        # Act
        detections = detect_defects_in_frame(frame, confidence_threshold=0.5)
        
        # Assert
        assert len(detections) == 1
        assert detections[0]['coordinates'] == [100.0, 100.0, 200.0, 200.0]
        assert detections[0]['confidence'] == 0.85
        assert detections[0]['defect_label'] == "defective"
        mock_model.predict.assert_called_once_with(source=frame, conf=0.5, verbose=False)
    
    @patch('app.defect_detection_model')
    def test_detect_defects_in_frame_no_detections(self, mock_model):
        """Test frame with no defect detections"""
        # Arrange
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        mock_result = Mock()
        mock_result.boxes = []
        mock_model.predict.return_value = [mock_result]
        
        # Act
        detections = detect_defects_in_frame(frame, confidence_threshold=0.5)
        
        # Assert
        assert len(detections) == 0
    
    @patch('app.defect_detection_model')
    def test_detect_defects_in_frame_exception_handling(self, mock_model):
        """Test defect detection with model exception"""
        # Arrange
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_model.predict.side_effect = Exception("Model error")
        
        # Act
        detections = detect_defects_in_frame(frame)
        
        # Assert
        assert len(detections) == 0


class TestImageProcessing:
    """Test image processing and cropping functionality"""
    
    def test_crop_detection_from_frame_valid_coordinates(self):
        """Test successful cropping with valid coordinates"""
        # Arrange
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        coordinates = [100.0, 100.0, 200.0, 200.0]
        
        # Act
        crop = crop_detection_from_frame(frame, coordinates)
        
        # Assert
        assert crop is not None
        assert crop.shape == (100, 100, 3)
    
    def test_crop_detection_from_frame_invalid_coordinates(self):
        """Test cropping with invalid coordinates"""
        # Arrange
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        coordinates = [200.0, 200.0, 100.0, 100.0]  # x2 < x1, y2 < y1
        
        # Act
        crop = crop_detection_from_frame(frame, coordinates)
        
        # Assert
        assert crop is None
    
    def test_crop_detection_from_frame_out_of_bounds(self):
        """Test cropping with coordinates outside frame bounds"""
        # Arrange
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        coordinates = [600.0, 400.0, 700.0, 500.0]  # Exceeds frame width/height
        
        # Act
        crop = crop_detection_from_frame(frame, coordinates)
        
        # Assert
        assert crop is not None  # Should be clamped to valid bounds
        assert crop.shape[0] > 0 and crop.shape[1] > 0
    
    def test_crop_detection_exception_handling(self):
        """Test crop detection with invalid input"""
        # Arrange
        frame = None
        coordinates = [100, 100, 200, 200]
        
        # Act
        crop = crop_detection_from_frame(frame, coordinates)
        
        # Assert
        assert crop is None


class TestQRBarcodeReading:
    """Test QR code and barcode reading functionality"""
    
    @patch('cv2.QRCodeDetector')
    def test_read_qr_code_success(self, mock_detector_class):
        """Test successful QR code reading"""
        # Arrange
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_detector = Mock()
        mock_detector.detectAndDecode.return_value = ("QR12345", None, None)
        mock_detector_class.return_value = mock_detector
        
        # Act
        code_id = read_qr_or_barcode_from_crop(crop)
        
        # Assert
        assert code_id == "QR12345"
        mock_detector.detectAndDecode.assert_called_once_with(crop)
    
    @patch('cv2.QRCodeDetector')
    def test_read_qr_code_empty_result(self, mock_detector_class):
        """Test QR code reading with empty result"""
        # Arrange
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_detector = Mock()
        mock_detector.detectAndDecode.return_value = ("", None, None)
        mock_detector_class.return_value = mock_detector
        
        # Act
        code_id = read_qr_or_barcode_from_crop(crop)
        
        # Assert
        assert code_id is None
    
    @patch('cv2.QRCodeDetector')
    @patch('pyzbar.pyzbar.decode')
    def test_read_barcode_fallback(self, mock_pyzbar, mock_detector_class):
        """Test barcode reading when QR fails"""
        # Arrange
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Mock QR detection to fail
        mock_detector = Mock()
        mock_detector.detectAndDecode.return_value = ("", None, None)
        mock_detector_class.return_value = mock_detector
        
        # Mock barcode detection to succeed
        mock_barcode = Mock()
        mock_barcode.data.decode.return_value = "BAR123456"
        mock_pyzbar.return_value = [mock_barcode]
        
        # Act
        code_id = read_qr_or_barcode_from_crop(crop)
        
        # Assert
        assert code_id == "BAR123456"
    
    def test_read_qr_or_barcode_exception_handling(self):
        """Test QR/barcode reading with invalid crop"""
        # Arrange
        crop = None
        
        # Act
        code_id = read_qr_or_barcode_from_crop(crop)
        
        # Assert
        assert code_id is None


class TestFrameAnnotation:
    """Test frame annotation functionality"""
    
    def test_annotate_frame_with_defect_has_code(self):
        """Test frame annotation when code is present"""
        # Arrange
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detection = {
            'coordinates': [100, 100, 200, 200],
            'confidence': 0.85,
            'defect_label': 'defective'
        }
        
        # Act
        annotated_frame = annotate_frame_with_defect(
            frame, detection, has_code=True, code_id="QR12345"
        )
        
        # Assert
        assert annotated_frame is not None
        assert annotated_frame.shape == frame.shape
        assert annotated_frame.dtype == np.uint8
    
    def test_annotate_frame_without_code(self):
        """Test frame annotation when no code is present"""
        # Arrange
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detection = {
            'coordinates': [100, 100, 200, 200],
            'confidence': 0.85,
            'defect_label': 'defective'
        }
        
        # Act
        annotated_frame = annotate_frame_with_defect(
            frame, detection, has_code=False, code_id=None
        )
        
        # Assert
        # Should return original frame unchanged when no code
        assert np.array_equal(annotated_frame, frame)


class TestSessionTracking:
    """Test session tracking and QR history management"""
    
    def setup_method(self):
        """Clear session data before each test"""
        session_qr_tracker.clear()
        session_qr_history.clear()
    
    def test_track_code_detection_history_new_session(self):
        """Test tracking code detection for new session"""
        # Arrange
        session_id = "test123"
        code_id = "QR12345"
        defect_label = "defective"
        frame_number = 100
        
        # Act
        track_code_detection_history(session_id, code_id, defect_label, frame_number)
        
        # Assert
        assert session_id in session_qr_history
        assert code_id in session_qr_history[session_id]
        assert len(session_qr_history[session_id][code_id]['detections']) == 1
        assert session_qr_history[session_id][code_id]['first_frame'] == frame_number
        assert session_qr_history[session_id][code_id]['last_frame'] == frame_number
    
    def test_track_code_detection_history_existing_code(self):
        """Test tracking additional detection for existing code"""
        # Arrange
        session_id = "test123"
        code_id = "QR12345"
        
        # Add first detection
        track_code_detection_history(session_id, code_id, "defective", 100)
        
        # Act - Add second detection
        track_code_detection_history(session_id, code_id, "not defective", 150)
        
        # Assert
        assert len(session_qr_history[session_id][code_id]['detections']) == 2
        assert session_qr_history[session_id][code_id]['first_frame'] == 100
        assert session_qr_history[session_id][code_id]['last_frame'] == 150
    
    def test_get_final_code_decision_mode_strategy(self):
        """Test final decision using mode (most frequent) strategy"""
        # Arrange
        session_id = "test123"
        code_id = "QR12345"
        
        # Add multiple detections with "defective" being more frequent
        track_code_detection_history(session_id, code_id, "defective", 100)
        track_code_detection_history(session_id, code_id, "defective", 101)
        track_code_detection_history(session_id, code_id, "not defective", 102)
        
        # Act
        final_decision = get_final_code_decision(session_id, code_id)
        
        # Assert
        assert final_decision == "defective"
    
    def test_get_final_code_decision_nonexistent_code(self):
        """Test final decision for non-existent code"""
        # Act
        final_decision = get_final_code_decision("nonexistent", "QR999")
        
        # Assert
        assert final_decision == "unknown"
    
    def test_should_save_code_detection_final_new_code(self):
        """Test saving decision for new code"""
        # Arrange
        session_id = "test123"
        code_id = "QR12345"
        
        # Act
        should_save = should_save_code_detection_final(session_id, code_id)
        
        # Assert
        assert should_save is True
        assert code_id in session_qr_tracker[session_id]
    
    def test_should_save_code_detection_final_existing_code(self):
        """Test saving decision for already processed code"""
        # Arrange
        session_id = "test123"
        code_id = "QR12345"
        
        # First call
        should_save_code_detection_final(session_id, code_id)
        
        # Act - Second call for same code
        should_save = should_save_code_detection_final(session_id, code_id)
        
        # Assert
        assert should_save is False


class TestUtilityFunctions:
    """Test utility functions"""
    
    @patch('glob.glob')
    @patch('os.unlink')
    @patch('os.path.isfile')
    def test_clean_old_videos_success(self, mock_isfile, mock_unlink, mock_glob):
        """Test successful cleaning of old video files"""
        # Arrange
        mock_glob.return_value = ['video1.mp4', 'video2.avi']
        mock_isfile.return_value = True
        
        # Act
        clean_old_videos()
        
        # Assert
        assert mock_unlink.call_count == 2
        mock_unlink.assert_any_call('video1.mp4')
        mock_unlink.assert_any_call('video2.avi')
    
    @patch('glob.glob')
    def test_clean_old_videos_no_files(self, mock_glob):
        """Test cleaning when no video files exist"""
        # Arrange
        mock_glob.return_value = []
        
        # Act
        clean_old_videos()  # Should not raise exception
        
        # Assert
        mock_glob.assert_called_once()
    
    @patch('os.path.exists')
    @patch('pandas.read_csv')
    def test_generate_unique_session_id_with_existing_csv(self, mock_read_csv, mock_exists):
        """Test generating unique session ID when CSV exists"""
        # Arrange
        mock_exists.return_value = True
        mock_df = pd.DataFrame({'session_id': ['abc12345', 'def67890']})
        mock_read_csv.return_value = mock_df
        
        # Act
        session_id = generate_unique_session_id()
        
        # Assert
        assert len(session_id) == 8
        assert session_id not in ['abc12345', 'def67890']
    
    @patch('os.path.exists')
    def test_generate_unique_session_id_no_csv(self, mock_exists):
        """Test generating session ID when no CSV exists"""
        # Arrange
        mock_exists.return_value = False
        
        # Act
        session_id = generate_unique_session_id()
        
        # Assert
        assert len(session_id) == 8
        assert isinstance(session_id, str)
    
    @patch('pandas.DataFrame.to_csv')
    @patch('os.path.exists')
    def test_save_defect_results_to_csv_new_file(self, mock_exists, mock_to_csv):
        """Test saving results to new CSV file"""
        # Arrange
        mock_exists.return_value = False
        results = [
            {
                'session_id': 'test123',
                'qr_id': 'QR12345',
                'defect_label': 'defective',
                'time': '2023-01-01 12:00:00'
            }
        ]
        
        # Act
        save_defect_results_to_csv(results)
        
        # Assert
        mock_to_csv.assert_called_once()
    
    def test_save_defect_results_to_csv_empty_results(self):
        """Test saving empty results"""
        # Arrange
        results = []
        
        # Act
        save_defect_results_to_csv(results)  # Should not raise exception
        
        # Assert - Function should handle empty results gracefully
        assert True  # If we reach here, no exception was raised


class TestSessionDataIntegrity:
    """Test session data integrity and edge cases"""
    
    def setup_method(self):
        """Clear session data before each test"""
        session_qr_tracker.clear()
        session_qr_history.clear()
    
    def test_multiple_sessions_isolation(self):
        """Test that multiple sessions don't interfere with each other"""
        # Arrange
        session1 = "sess001"
        session2 = "sess002"
        code_id = "QR12345"
        
        # Act
        track_code_detection_history(session1, code_id, "defective", 100)
        track_code_detection_history(session2, code_id, "not defective", 100)
        
        # Assert
        assert session1 in session_qr_history
        assert session2 in session_qr_history
        assert session_qr_history[session1][code_id]['detections'][0]['label'] == "defective"
        assert session_qr_history[session2][code_id]['detections'][0]['label'] == "not defective"
    
    def test_concurrent_code_tracking(self):
        """Test tracking multiple codes in same session"""
        # Arrange
        session_id = "test123"
        code1 = "QR12345"
        code2 = "QR67890"
        
        # Act
        track_code_detection_history(session_id, code1, "defective", 100)
        track_code_detection_history(session_id, code2, "not defective", 101)
        
        # Assert
        assert len(session_qr_history[session_id]) == 2
        assert code1 in session_qr_history[session_id]
        assert code2 in session_qr_history[session_id]


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])