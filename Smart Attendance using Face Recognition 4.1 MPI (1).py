# src/__init__.py
"""
Smart Attendance System using Face Recognition
An automated attendance management system
"""

__version__ = "1.0.0"
__author__ = "AI Engineer"

from .face_engine import FaceRecognitionEngine
from .database import AttendanceDatabase
from .camera import CameraHandler
from .models import Student, AttendanceRecord