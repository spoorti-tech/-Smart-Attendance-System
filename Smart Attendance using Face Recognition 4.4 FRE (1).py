# src/face_engine.py
"""
Face Recognition Engine
Handles face detection, encoding, and recognition
"""

import cv2
import numpy as np
import face_recognition
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import pickle
import logging
import base64
from datetime import datetime

from .models import Student, RecognitionResult

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FaceRecognitionEngine:
    """
    Face recognition engine using dlib's face_recognition library
    """
    
    def __init__(self, encodings_path: str = "models/encodings.pkl"):
        """Initialize face recognition engine"""
        self.encodings_path = Path(encodings_path)
        self.encodings_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load or initialize encodings database
        self.known_encodings = []
        self.known_students = {}
        self._load_encodings()
        
        # Recognition parameters
        self.tolerance = 0.6  # Lower = more strict
        self.num_jitters = 1  # Number of times to sample image for encoding
    
    def _load_encodings(self):
        """Load face encodings from file"""
        if self.encodings_path.exists():
            try:
                with open(self.encodings_path, 'rb') as f:
                    data = pickle.load(f)
                    self.known_encodings = data.get('encodings', [])
                    self.known_students = data.get('students', {})
                logger.info(f"Loaded {len(self.known_encodings)} face encodings")
            except Exception as e:
                logger.error(f"Error loading encodings: {e}")
                self.known_encodings = []
                self.known_students = {}
        else:
            logger.info("No existing encodings found. Starting fresh.")
    
    def _save_encodings(self):
        """Save face encodings to file"""
        data = {
            'encodings': self.known_encodings,
            'students': self.known_students,
            'updated_at': datetime.now().isoformat()
        }
        
        with open(self.encodings_path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"Saved {len(self.known_encodings)} face encodings")
    
    def encode_face(self, image_path: str) -> Optional[np.ndarray]:
        """
        Encode a face from an image file
        
        Args:
            image_path: Path to image file
            
        Returns:
            Face encoding array or None if no face found
        """
        try:
            # Load image
            image = face_recognition.load_image_file(image_path)
            
            # Get face encodings
            encodings = face_recognition.face_encodings(
                image, 
                num_jitters=self.num_jitters
            )
            
            if len(encodings) > 0:
                return encodings[0]
            else:
                logger.warning(f"No face found in {image_path}")
                return None
                
        except Exception as e:
            logger.error(f"Error encoding face from {image_path}: {e}")
            return None
    
    def encode_face_from_array(self, image_array: np.ndarray) -> Optional[np.ndarray]:
        """
        Encode a face from numpy array
        
        Args:
            image_array: RGB image array
            
        Returns:
            Face encoding array or None if no face found
        """
        try:
            # Get face encodings
            encodings = face_recognition.face_encodings(
                image_array,
                num_jitters=self.num_jitters
            )
            
            if len(encodings) > 0:
                return encodings[0]
            else:
                return None
                
        except Exception as e:
            logger.error(f"Error encoding face: {e}")
            return None
    
    def add_student_face(self, student: Student, image_path: str) -> bool:
        """
        Add a student's face to the database
        
        Args:
            student: Student information
            image_path: Path to student's photo
            
        Returns:
            True if successful, False otherwise
        """
        encoding = self.encode_face(image_path)
        
        if encoding is None:
            logger.error(f"No face found for student {student.student_id}")
            return False
        
        # Add to encodings list
        self.known_encodings.append(encoding)
        
        # Add student info
        self.known_students[student.student_id] = {
            'name': student.name,
            'department': student.department,
            'encoding_index': len(self.known_encodings) - 1
        }
        
        # Save to file
        self._save_encodings()
        
        logger.info(f"Added face for student: {student.name} ({student.student_id})")
        return True
    
    def add_student_face_encoding(self, student: Student, encoding: np.ndarray) -> bool:
        """
        Add a student's face encoding directly
        
        Args:
            student: Student information
            encoding: Face encoding array
            
        Returns:
            True if successful, False otherwise
        """
        if encoding is None or len(encoding) == 0:
            return False
        
        # Add to encodings list
        self.known_encodings.append(encoding)
        
        # Add student info
        self.known_students[student.student_id] = {
            'name': student.name,
            'department': student.department,
            'encoding_index': len(self.known_encodings) - 1
        }
        
        # Save to file
        self._save_encodings()
        
        logger.info(f"Added face encoding for student: {student.name} ({student.student_id})")
        return True
    
    def recognize_face(self, image_array: np.ndarray) -> List[RecognitionResult]:
        """
        Recognize faces in an image
        
        Args:
            image_array: RGB image array
            
        Returns:
            List of RecognitionResult objects
        """
        results = []
        
        try:
            # Get face locations and encodings
            face_locations = face_recognition.face_locations(
                image_array, 
                model='hog'  # Use HOG for faster processing
            )
            
            face_encodings = face_recognition.face_encodings(
                image_array, 
                face_locations,
                num_jitters=self.num_jitters
            )
            
            # Compare with known faces
            for i, (face_encoding, face_location) in enumerate(zip(face_encodings, face_locations)):
                matches = face_recognition.compare_faces(
                    self.known_encodings, 
                    face_encoding,
                    tolerance=self.tolerance
                )
                
                name = "Unknown"
                student_id = None
                confidence = 0.0
                
                # Find best match
                if True in matches:
                    face_distances = face_recognition.face_distance(
                        self.known_encodings, 
                        face_encoding
                    )
                    
                    best_match_index = np.argmin(face_distances)
                    
                    if matches[best_match_index]:
                        name = self.known_students.get(
                            list(self.known_students.keys())[best_match_index], {}
                        ).get('name', 'Unknown')
                        
                        student_id = list(self.known_students.keys())[best_match_index]
                        confidence = 1 - face_distances[best_match_index]
                
                results.append(RecognitionResult(
                    success=True,
                    student_id=student_id,
                    name=name,
                    confidence=confidence
                ))
            
            if not results:
                results.append(RecognitionResult(
                    success=False,
                    error_message="No faces detected"
                ))
                
        except Exception as e:
            logger.error(f"Error during face recognition: {e}")
            results.append(RecognitionResult(
                success=False,
                error_message=str(e)
            ))
        
        return results
    
    def recognize_face_single(self, image_array: np.ndarray) -> RecognitionResult:
        """
        Recognize a single face (for attendance)
        
        Args:
            image_array: RGB image array
            
        Returns:
            RecognitionResult object
        """
        results = self.recognize_face(image_array)
        
        if results and results[0].success:
            return results[0]
        else:
            return RecognitionResult(
                success=False,
                error_message=results[0].error_message if results else "No face detected"
            )
    
    def remove_student(self, student_id: str) -> bool:
        """
        Remove a student from the face database
        
        Args:
            student_id: Student ID to remove
            
        Returns:
            True if successful, False otherwise
        """
        if student_id not in self.known_students:
            logger.warning(f"Student {student_id} not found in database")
            return False
        
        # Get encoding index
        encoding_index = self.known_students[student_id]['encoding_index']
        
        # Remove from lists
        try:
            self.known_encodings.pop(encoding_index)
            del self.known_students[student_id]
            
            # Rebuild indices for remaining students
            for sid, info in self.known_students.items():
                if info['encoding_index'] > encoding_index:
                    info['encoding_index'] -= 1
            
            # Save updated encodings
            self._save_encodings()
            
            logger.info(f"Removed student {student_id} from face database")
            return True
            
        except Exception as e:
            logger.error(f"Error removing student: {e}")
            return False
    
    def get_student_count(self) -> int:
        """Get number of registered students"""
        return len(self.known_students)
    
    def get_all_students(self) -> List[Dict]:
        """Get all registered students"""
        return [
            {'student_id': sid, **info}
            for sid, info in self.known_students.items()
        ]
    
    def update_tolerance(self, tolerance: float):
        """
        Update recognition tolerance
        
        Args:
            tolerance: New tolerance value (0.0 - 1.0)
        """
        self.tolerance = max(0.0, min(1.0, tolerance))
        logger.info(f"Updated tolerance to {self.tolerance}")
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            'total_encodings': len(self.known_encodings),
            'total_students': len(self.known_students),
            'tolerance': self.tolerance,
            'num_jitters': self.num_jitters
        }