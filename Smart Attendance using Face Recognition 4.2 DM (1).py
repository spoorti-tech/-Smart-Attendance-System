# src/models.py
"""
Data Models for Smart Attendance System
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List

@dataclass
class Student:
    """Student data model"""
    id: Optional[int] = None
    student_id: str = ""
    name: str = ""
    email: str = ""
    department: str = ""
    year: int = 0
    face_encoding: Optional[List[float]] = None
    photo_path: str = ""
    created_at: datetime = None
    updated_at: datetime = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.updated_at is None:
            self.updated_at = datetime.now()

@dataclass
class AttendanceRecord:
    """Attendance record data model"""
    id: Optional[int] = None
    student_id: str = ""
    student_name: str = ""
    department: str = ""
    date: str = ""
    check_in_time: str = ""
    check_out_time: Optional[str] = None
    status: str = "Present"
    confidence: float = 0.0
    image_path: str = ""
    created_at: datetime = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()

@dataclass
class DailySummary:
    """Daily attendance summary"""
    date: str
    total_students: int
    present: int
    absent: int
    late: int
    attendance_rate: float

@dataclass
class RecognitionResult:
    """Face recognition result"""
    success: bool
    student_id: Optional[str] = None
    name: Optional[str] = None
    confidence: float = 0.0
    encoding: Optional[List[float]] = None
    error_message: Optional[str] = None