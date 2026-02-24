# src/database.py
"""
Database Management Module for Smart Attendance System
Handles SQLite database operations
"""

import sqlite3
import pandas as pd
from datetime import datetime, date
from typing import List, Optional, Dict
from pathlib import Path
import logging

from .models import Student, AttendanceRecord, DailySummary

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttendanceDatabase:
    """
    SQLite database manager for attendance system
    """
    
    def __init__(self, db_path: str = "data/attendance.db"):
        """Initialize database connection"""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _get_connection(self):
        """Get database connection"""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_database(self):
        """Initialize database tables"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # Create students table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                email TEXT,
                department TEXT,
                year INTEGER DEFAULT 1,
                face_encoding BLOB,
                photo_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create attendance table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                student_name TEXT,
                department TEXT,
                date TEXT NOT NULL,
                check_in_time TEXT,
                check_out_time TEXT,
                status TEXT DEFAULT 'Present',
                confidence REAL DEFAULT 0.0,
                image_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            )
        ''')
        
        # Create index for faster queries
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_attendance_date 
            ON attendance(date)
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_attendance_student 
            ON attendance(student_id, date)
        ''')
        
        conn.commit()
        conn.close()
        logger.info("Database initialized successfully")
    
    # ==================== Student Operations ====================
    
    def add_student(self, student: Student) -> int:
        """Add a new student to database"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO students 
                (student_id, name, email, department, year, face_encoding, photo_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                student.student_id,
                student.name,
                student.email,
                student.department,
                student.year,
                student.face_encoding,
                student.photo_path
            ))
            
            student_id = cursor.lastrowid
            conn.commit()
            logger.info(f"Student added: {student.name} ({student.student_id})")
            return student_id
            
        except sqlite3.IntegrityError:
            logger.error(f"Student already exists: {student.student_id}")
            raise ValueError(f"Student ID {student.student_id} already exists")
        finally:
            conn.close()
    
    def update_student(self, student: Student) -> bool:
        """Update student information"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                UPDATE students SET
                    name = ?,
                    email = ?,
                    department = ?,
                    year = ?,
                    face_encoding = ?,
                    photo_path = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE student_id = ?
            ''', (
                student.name,
                student.email,
                student.department,
                student.year,
                student.face_encoding,
                student.photo_path,
                student.student_id
            ))
            
            conn.commit()
            return cursor.rowcount > 0
            
        finally:
            conn.close()
    
    def delete_student(self, student_id: str) -> bool:
        """Delete a student from database"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()
    
    def get_student(self, student_id: str) -> Optional[Student]:
        """Get student by ID"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute("SELECT * FROM students WHERE student_id = ?", (student_id,))
            row = cursor.fetchone()
            
            if row:
                return Student(
                    id=row['id'],
                    student_id=row['student_id'],
                    name=row['name'],
                    email=row['email'],
                    department=row['department'],
                    year=row['year'],
                    face_encoding=row['face_encoding'],
                    photo_path=row['photo_path'],
                    created_at=datetime.fromisoformat(row['created_at']) if row['created_at'] else None,
                    updated_at=datetime.fromisoformat(row['updated_at']) if row['updated_at'] else None
                )
            return None
        finally:
            conn.close()
    
    def get_all_students(self) -> List[Student]:
        """Get all students"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute("SELECT * FROM students ORDER BY name")
            rows = cursor.fetchall()
            
            students = []
            for row in rows:
                students.append(Student(
                    id=row['id'],
                    student_id=row['student_id'],
                    name=row['name'],
                    email=row['email'],
                    department=row['department'],
                    year=row['year'],
                    face_encoding=row['face_encoding'],
                    photo_path=row['photo_path'],
                    created_at=datetime.fromisoformat(row['created_at']) if row['created_at'] else None,
                    updated_at=datetime.fromisoformat(row['updated_at']) if row['updated_at'] else None
                ))
            return students
        finally:
            conn.close()
    
    def get_students_by_department(self, department: str) -> List[Student]:
        """Get students by department"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute("SELECT * FROM students WHERE department = ? ORDER BY name", (department,))
            rows = cursor.fetchall()
            
            students = []
            for row in rows:
                students.append(Student(
                    id=row['id'],
                    student_id=row['student_id'],
                    name=row['name'],
                    email=row['email'],
                    department=row['department'],
                    year=row['year'],
                    face_encoding=row['face_encoding'],
                    photo_path=row['photo_path'],
                    created_at=datetime.fromisoformat(row['created_at']) if row['created_at'] else None,
                    updated_at=datetime.fromisoformat(row['updated_at']) if row['updated_at'] else None
                ))
            return students
        finally:
            conn.close()
    
    # ==================== Attendance Operations ====================
    
    def mark_attendance(self, record: AttendanceRecord) -> int:
        """Mark attendance for a student"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            # Check if already marked today
            cursor.execute('''
                SELECT * FROM attendance 
                WHERE student_id = ? AND date = ?
            ''', (record.student_id, record.date))
            
            existing = cursor.fetchone()
            
            if existing:
                # Update check-out time
                cursor.execute('''
                    UPDATE attendance SET
                        check_out_time = ?,
                        image_path = ?
                    WHERE student_id = ? AND date = ?
                ''', (
                    record.check_out_time,
                    record.image_path,
                    record.student_id,
                    record.date
                ))
            else:
                # Insert new record
                cursor.execute('''
                    INSERT INTO attendance 
                    (student_id, student_name, department, date, check_in_time, 
                     status, confidence, image_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    record.student_id,
                    record.student_name,
                    record.department,
                    record.date,
                    record.check_in_time,
                    record.status,
                    record.confidence,
                    record.image_path
                ))
            
            conn.commit()
            return cursor.lastrowid
            
        finally:
            conn.close()
    
    def get_attendance_by_date(self, date_str: str) -> List[AttendanceRecord]:
        """Get attendance records for a specific date"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                SELECT * FROM attendance 
                WHERE date = ? 
                ORDER BY check_in_time
            ''', (date_str,))
            rows = cursor.fetchall()
            
            return [self._row_to_attendance_record(row) for row in rows]
        finally:
            conn.close()
    
    def get_attendance_by_student(self, student_id: str, 
                                   start_date: str = None, 
                                   end_date: str = None) -> List[AttendanceRecord]:
        """Get attendance records for a student"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            query = "SELECT * FROM attendance WHERE student_id = ?"
            params = [student_id]
            
            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            
            query += " ORDER BY date DESC, check_in_time DESC"
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            return [self._row_to_attendance_record(row) for row in rows]
        finally:
            conn.close()
    
    def get_daily_summary(self, date_str: str) -> DailySummary:
        """Get daily attendance summary"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            # Total registered students
            cursor.execute("SELECT COUNT(DISTINCT student_id) FROM students")
            total_students = cursor.fetchone()[0]
            
            # Present students
            cursor.execute('''
                SELECT COUNT(DISTINCT student_id) FROM attendance 
                WHERE date = ? AND status = 'Present'
            ''', (date_str,))
            present = cursor.fetchone()[0]
            
            # Late arrivals (after 9:00 AM)
            cursor.execute('''
                SELECT COUNT(*) FROM attendance 
                WHERE date = ? AND check_in_time > '09:00:00'
            ''', (date_str,))
            late = cursor.fetchone()[0]
            
            absent = total_students - present
            
            attendance_rate = (present / total_students * 100) if total_students > 0 else 0
            
            return DailySummary(
                date=date_str,
                total_students=total_students,
                present=present,
                absent=absent,
                late=late,
                attendance_rate=attendance_rate
            )
        finally:
            conn.close()
    
    def get_attendance_dataframe(self, start_date: str = None, 
                                  end_date: str = None,
                                  department: str = None) -> pd.DataFrame:
        """Get attendance data as DataFrame for analysis"""
        conn = self._get_connection()
        
        try:
            query = "SELECT * FROM attendance WHERE 1=1"
            params = []
            
            if start_date:
                query += " AND date >= ?"
                params.append(start_date)
            if end_date:
                query += " AND date <= ?"
                params.append(end_date)
            if department:
                query += " AND department = ?"
                params.append(department)
            
            query += " ORDER BY date DESC, check_in_time DESC"
            
            return pd.read_sql_query(query, conn, params=params)
        finally:
            conn.close()
    
    def _row_to_attendance_record(self, row) -> AttendanceRecord:
        """Convert database row to AttendanceRecord"""
        return AttendanceRecord(
            id=row['id'],
            student_id=row['student_id'],
            student_name=row['student_name'],
            department=row['department'],
            date=row['date'],
            check_in_time=row['check_in_time'],
            check_out_time=row['check_out_time'],
            status=row['status'],
            confidence=row['confidence'],
            image_path=row['image_path'],
            created_at=datetime.fromisoformat(row['created_at']) if row['created_at'] else None
        )
    
    # ==================== Statistics ====================
    
    def get_department_stats(self, date_str: str = None) -> pd.DataFrame:
        """Get attendance statistics by department"""
        conn = self._get_connection()
        
        try:
            date_filter = f"AND date = '{date_str}'" if date_str else ""
            
            query = f'''
                SELECT 
                    department,
                    COUNT(DISTINCT student_id) as total_students,
                    COUNT(CASE WHEN status = 'Present' THEN 1 END) as present,
                    COUNT(CASE WHEN status = 'Absent' THEN 1 END) as absent,
                    ROUND(
                        COUNT(CASE WHEN status = 'Present' THEN 1 END) * 100.0 / 
                        COUNT(DISTINCT student_id), 2
                    ) as attendance_rate
                FROM attendance
                WHERE 1=1 {date_filter}
                GROUP BY department
            '''
            
            return pd.read_sql_query(query, conn)
        finally:
            conn.close()
    
    def get_weekly_trends(self, weeks: int = 4) -> pd.DataFrame:
        """Get weekly attendance trends"""
        conn = self._get_connection()
        
        try:
            query = '''
                SELECT 
                    date,
                    COUNT(DISTINCT student_id) as present_count
                FROM attendance
                WHERE date >= date('now', ?)
                GROUP BY date
                ORDER BY date
            '''
            
            return pd.read_sql_query(query, conn, params=[f'-{weeks} weeks'])
        finally:
            conn.close()
    
    def clear_all_data(self):
        """Clear all data (use with caution)"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute("DELETE FROM attendance")
            cursor.execute("DELETE FROM students")
            conn.commit()
            logger.warning("All data cleared from database")
        finally:
            conn.close()