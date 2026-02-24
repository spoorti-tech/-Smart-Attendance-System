# src/camera.py
"""
Camera Handling Module
Manages webcam access and frame capture
"""

import cv2
import numpy as np
from typing import Optional, Generator, Tuple
import threading
import time
from pathlib import Path
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CameraHandler:
    """
    Camera handler for video capture and processing
    """
    
    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
        """
        Initialize camera handler
        
        Args:
            camera_index: Camera device index (0 for default webcam)
            width: Frame width
            height: Frame height
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None
        self.is_running = False
        self.frame = None
        self.lock = threading.Lock()
    
    def start(self) -> bool:
        """
        Start camera capture
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            
            if not self.cap.isOpened():
                logger.error("Failed to open camera")
                return False
            
            # Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            
            # Start capture thread
            self.is_running = True
            self.capture_thread = threading.Thread(target=self._capture_loop)
            self.capture_thread.daemon = True
            self.capture_thread.start()
            
            logger.info(f"Camera started (index: {self.camera_index})")
            return True
            
        except Exception as e:
            logger.error(f"Error starting camera: {e}")
            return False
    
    def stop(self):
        """Stop camera capture"""
        self.is_running = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        logger.info("Camera stopped")
    
    def _capture_loop(self):
        """Continuous capture loop"""
        while self.is_running:
            ret, frame = self.cap.read()
            
            if ret:
                with self.lock:
                    self.frame = frame.copy()
            else:
                time.sleep(0.01)
    
    def get_frame(self) -> Optional[np.ndarray]:
        """
        Get current frame
        
        Returns:
            Current frame or None
        """
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
        return None
    
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a single frame
        
        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None:
            return False, None
        
        ret, frame = self.cap.read()
        return ret, frame
    
    def capture_image(self, save_path: str = None) -> Optional[np.ndarray]:
        """
        Capture and optionally save an image
        
        Args:
            save_path: Path to save image (optional)
            
        Returns:
            Captured frame
        """
        ret, frame = self.read_frame()
        
        if ret and save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(save_path, frame)
            logger.info(f"Image saved to {save_path}")
        
        return frame if ret else None
    
    def capture_student_photo(self, student_id: str, save_dir: str = "known_faces") -> Optional[str]:
        """
        Capture a photo for student registration
        
        Args:
            student_id: Student ID
            save_dir: Directory to save photo
            
        Returns:
            Path to saved image or None
        """
        ret, frame = self.read_frame()
        
        if not ret:
            return None
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{student_id}_{timestamp}.jpg"
        save_path = Path(save_dir) / filename
        
        # Save image
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), frame)
        
        logger.info(f"Student photo saved: {save_path}")
        return str(save_path)
    
    def draw_face_box(self, frame: np.ndarray, 
                      top: int, right: int, 
                      bottom: int, left: int,
                      name: str = "",
                      confidence: float = 0.0,
                      color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        Draw face bounding box on frame
        
        Args:
            frame: Image frame
            top, right, bottom, left: Face coordinates
            name: Name label
            confidence: Recognition confidence
            color: Box color (BGR)
            
        Returns:
            Frame with bounding box
        """
        # Draw rectangle
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        
        # Draw label background
        label_height = 30
        cv2.rectangle(
            frame, 
            (left, top - label_height), 
            (right, top), 
            color, 
            cv2.FILLED
        )
        
        # Draw label text
        font = cv2.FONT_HERSHEY_SIMPLEX
        label = f"{name}" if confidence == 0 else f"{name} ({confidence:.1%})"
        
        # Scale text to fit
        font_scale = 0.6
        text_size = cv2.getTextSize(label, font, font_scale, 1)[0]
        
        if text_size[0] > (right - left):
            font_scale = 0.5 * (right - left) / text_size[0]
            text_size = cv2.getTextSize(label, font, font_scale, 1)[0]
        
        cv2.putText(
            frame, 
            label, 
            (left + 5, top - 8), 
            font, 
            font_scale, 
            (255, 255, 255), 
            1
        )
        
        return frame
    
    def get_frame_rgb(self) -> Optional[np.ndarray]:
        """
        Get current frame in RGB format
        
        Returns:
            RGB frame or None
        """
        frame = self.get_frame()
        
        if frame is not None:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        return None
    
    def is_active(self) -> bool:
        """Check if camera is active"""
        return self.is_running and self.cap is not None and self.cap.isOpened()
    
    def get_camera_info(self) -> Dict:
        """Get camera information"""
        if self.cap is None:
            return {'status': 'not initialized'}
        
        return {
            'status': 'active' if self.is_running else 'inactive',
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.cap.get(cv2.CAP_PROP_FPS)
        }