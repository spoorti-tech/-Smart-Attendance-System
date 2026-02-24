# app.py
"""
Smart Attendance System using Face Recognition
==============================================
An automated attendance management system with face recognition
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, date
import time
import cv2

# Import custom modules
from src.face_engine import FaceRecognitionEngine
from src.database import AttendanceDatabase
from src.camera import CameraHandler
from src.models import Student, AttendanceRecord
from src.utils import (
    create_session_state, get_timestamp, get_date_string,
    format_time, get_attendance_color, plot_attendance_trends
)

# ============================================
# Page Configuration
# ============================================

st.set_page_config(
    page_title="Smart Attendance System",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #28a745;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ffc107;
        margin: 0.5rem 0;
    }
    .camera-container {
        border: 2px solid #1f77b4;
        border-radius: 0.5rem;
        overflow: hidden;
    }
    .student-photo {
        width: 80px;
        height: 80px;
        object-fit: cover;
        border-radius: 50%;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# Initialize Session State
# ============================================

create_session_state('face_engine', None)
create_session_state('database', None)
create_session_state('camera', None)
create_session_state('current_student', None)
create_session_state('attendance_mode', False)
create_session_state('last_marked_time', {})

def initialize_components():
    """Initialize all system components"""
    if st.session_state.face_engine is None:
        st.session_state.face_engine = FaceRecognitionEngine()
    
    if st.session_state.database is None:
        st.session_state.database = AttendanceDatabase()
    
    if st.session_state.camera is None:
        st.session_state.camera = CameraHandler()

# ============================================
# Helper Functions
# ============================================

def register_student(student_id, name, email, department, year, photo_file):
    """Register a new student"""
    initialize_components()
    
    # Save uploaded photo
    photo_path = f"known_faces/{student_id}_{photo_file.name}"
    Path("known_faces").mkdir(parents=True, exist_ok=True)
    
    with open(photo_path, 'wb') as f:
        f.write(photo_file.getbuffer())
    
    # Create student object
    student = Student(
        student_id=student_id,
        name=name,
        email=email,
        department=department,
        year=year,
        photo_path=photo_path
    )
    
    # Add to database
    try:
        st.session_state.database.add_student(student)
        
        # Add face encoding
        if st.session_state.face_engine.add_student_face(student, photo_path):
            return True, "Student registered successfully!"
        else:
            # Remove from database if face encoding failed
            st.session_state.database.delete_student(student_id)
            return False, "No face detected in the photo. Please upload a clear photo."
            
    except ValueError as e:
        return False, str(e)
    except Exception as e:
        return False, f"Error registering student: {str(e)}"

def mark_attendance_frame(frame):
    """Process a frame for attendance marking"""
    initialize_components()
    
    # Convert to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Recognize face
    result = st.session_state.face_engine.recognize_face_single(rgb_frame)
    
    if result.success and result.student_id:
        student_id = result.student_id
        
        # Check if already marked recently (within 1 minute)
        last_time = st.session_state.last_marked_time.get(student_id, 0)
        current_time = time.time()
        
        if current_time - last_time < 60:  # 60 seconds cooldown
            return {
                'recognized': True,
                'student_id': student_id,
                'name': result.name,
                'message': 'Already marked',
                'cooldown': True
            }
        
        # Get student info
        student = st.session_state.database.get_student(student_id)
        
        if student:
            # Mark attendance
            record = AttendanceRecord(
                student_id=student_id,
                student_name=student.name,
                department=student.department,
                date=get_date_string(),
                check_in_time=datetime.now().strftime("%H:%M:%S"),
                status='Present',
                confidence=result.confidence
            )
            
            st.session_state.database.mark_attendance(record)
            
            # Update last marked time
            st.session_state.last_marked_time[student_id] = current_time
            
            return {
                'recognized': True,
                'student_id': student_id,
                'name': result.name,
                'department': student.department,
                'confidence': result.confidence,
                'message': 'Attendance marked!'
            }
    
    return {
        'recognized': False,
        'message': 'Face not recognized'
    }

def delete_student(student_id):
    """Delete a student from the system"""
    initialize_components()
    
    # Remove from face database
    st.session_state.face_engine.remove_student(student_id)
    
    # Remove from main database
    return st.session_state.database.delete_student(student_id)

# ============================================
# Main Application
# ============================================

def main():
    """Main application function"""
    
    st.markdown('<p class="main-header">📸 Smart Attendance System</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.title("🎛️ Control Panel")
        
        # Navigation
        page = st.radio(
            "Navigate",
            ["Dashboard", "Take Attendance", "Register Student", "View Records", "Manage Students"]
        )
        
        st.markdown("---")
        
        # System Status
        st.subheader("📊 System Status")
        
        initialize_components()
        
        engine_info = st.session_state.face_engine.get_model_info()
        st.write(f"**Registered Students:** {engine_info['total_students']}")
        st.write(f"**Face Encodings:** {engine_info['total_encodings']}")
        
        # Quick Stats
        today_summary = st.session_state.database.get_daily_summary(get_date_string())
        st.write(f"**Today's Attendance:** {today_summary.present}/{today_summary.total_students}")
        st.write(f"**Rate:** {today_summary.attendance_rate:.1f}%")
    
    # Main Content
    if page == "Dashboard":
        show_dashboard()
    elif page == "Take Attendance":
        show_attendance_page()
    elif page == "Register Student":
        show_registration_page()
    elif page == "View Records":
        show_records_page()
    elif page == "Manage Students":
        show_manage_page()

def show_dashboard():
    """Show dashboard with overview"""
    initialize_components()
    
    # Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_students = st.session_state.face_engine.get_student_count()
        st.metric("Total Students", total_students)
    
    with col2:
        today_summary = st.session_state.database.get_daily_summary(get_date_string())
        st.metric("Present Today", today_summary.present)
    
    with col3:
        st.metric("Absent", today_summary.absent)
    
    with col4:
        st.metric("Attendance Rate", f"{today_summary.attendance_rate:.1f}%")
    
    # Charts Row
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("📈 Weekly Trends")
        weekly_data = st.session_state.database.get_weekly_trends(4)
        if not weekly_data.empty:
            fig = plot_attendance_trends(weekly_data)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No attendance data available yet.")
    
    with col_b:
        st.subheader("🏢 Department Stats")
        dept_stats = st.session_state.database.get_department_stats()
        if not dept_stats.empty:
            st.dataframe(
                dept_stats.style.background_gradient(cmap='Blues'),
                use_container_width=True
            )
        else:
            st.info("No department data available.")
    
    # Recent Activity
    st.subheader("🕐 Recent Attendance")
    recent_records = st.session_state.database.get_attendance_by_date(get_date_string())
    
    if recent_records:
        recent_df = pd.DataFrame([{
            'Time': format_time(r.check_in_time),
            'Name': r.student_name,
            'Department': r.department,
            'Status': r.status
        } for r in recent_records[-10:]])
        
        st.dataframe(recent_df, use_container_width=True)
    else:
        st.info("No attendance records for today.")

def show_attendance_page():
    """Show attendance taking interface"""
    initialize_components()
    
    st.subheader("📸 Take Attendance")
    
    # Camera Controls
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Start/Stop Camera
        if 'camera_active' not in st.session_state:
            st.session_state.camera_active = False
        
        camera_placeholder = st.empty()
        
        if st.session_state.camera_active:
            if st.button("🛑 Stop Camera"):
                st.session_state.camera.stop()
                st.session_state.camera_active = False
                st.rerun()
        else:
            if st.button("📷 Start Camera"):
                if st.session_state.camera.start():
                    st.session_state.camera_active = True
                    st.rerun()
    
    with col2:
        st.write("**Recognition Settings**")
        tolerance = st.slider("Tolerance", 0.3, 0.7, 0.6, 
                             help="Lower = More Strict")
        st.session_state.face_engine.update_tolerance(tolerance)
    
    # Camera Feed and Processing
    if st.session_state.camera_active:
        frame_placeholder = camera_placeholder.empty()
        
        # Process frames
        for _ in range(100):  # Process up to 100 frames
            frame = st.session_state.camera.get_frame()
            
            if frame is not None:
                # Process for attendance
                result = mark_attendance_frame(frame)
                
                # Draw bounding box if recognized
                if result.get('recognized'):
                    # Get face location (simplified - using center of frame)
                    h, w, _ = frame.shape
                    top, right, bottom, left = int(h*0.2), int(w*0.7), int(h*0.8), int(w*0.3)
                    
                    color = (0, 255, 0) if result.get('cooldown') else (0, 255, 0)
                    frame = st.session_state.camera.draw_face_box(
                        frame, top, right, bottom, left,
                        name=result.get('name', 'Unknown'),
                        confidence=result.get('confidence', 0)
                    )
                
                # Convert to RGB for display
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                
                # Show result
                if result.get('recognized'):
                    if not result.get('cooldown'):
                        st.success(f"✅ {result['name']} - Attendance Marked!")
                    else:
                        st.info(f"⏳ {result['name']} - Already marked recently")
                else:
                    st.warning("👀 Waiting for recognized faces...")
                
                time.sleep(0.05)  # Control frame rate
    
    # Manual Entry Section
    st.markdown("---")
    st.subheader("📝 Manual Entry")
    
    with st.form("manual_attendance"):
        col_m1, col_m2 = st.columns(2)
        
        with col_m1:
            manual_id = st.text_input("Student ID")
        with col_m2:
            manual_name = st.text_input("Student Name")
        
        submitted = st.form_submit_button("Mark Attendance")
        
        if submitted and manual_id:
            student = st.session_state.database.get_student(manual_id)
            
            if student:
                record = AttendanceRecord(
                    student_id=manual_id,
                    student_name=student.name,
                    department=student.department,
                    date=get_date_string(),
                    check_in_time=datetime.now().strftime("%H:%M:%S"),
                    status='Present',
                    confidence=1.0
                )
                st.session_state.database.mark_attendance(record)
                st.success(f"✅ Manual attendance marked for {student.name}")
            else:
                st.error("Student not found!")

def show_registration_page():
    """Show student registration interface"""
    initialize_components()
    
    st.subheader("👤 Register New Student")
    
    with st.form("registration_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            student_id = st.text_input("Student ID *", help="Unique identifier")
            name = st.text_input("Full Name *")
            email = st.text_input("Email Address")
        
        with col2:
            department = st.selectbox("Department", 
                ["Computer Science", "Engineering", "Business", "Arts", "Medicine", "Other"])
            year = st.selectbox("Year", [1, 2, 3, 4, 5])
            photo = st.file_uploader("Face Photo *", 
                                    type=['jpg', 'jpeg', 'png'],
                                    help="Upload a clear photo of the face")
        
        submitted = st.form_submit_button("Register Student")
        
        if submitted:
            if not student_id or not name or not photo:
                st.error("Please fill in all required fields!")
            else:
                success, message = register_student(
                    student_id, name, email, department, year, photo
                )
                
                if success:
                    st.success(f"✅ {message}")
                else:
                    st.error(f"❌ {message}")
    
    # Registration Guide
    st.markdown("---")
    st.subheader("📋 Registration Guidelines")
    
    st.info("""
    **Photo Requirements:**
    - ✅ Use a clear, well-lit photo
    - ✅ Face should be clearly visible
    - ✅ Look directly at the camera
    - ✅ No sunglasses or hats
    - ✅ Neutral expression preferred
    
    **Tips for Best Results:**
    - Use a recent photo that looks like you
    - Avoid group photos
    - Ensure good lighting
    """)

def show_records_page():
    """Show attendance records"""
    initialize_components()
    
    st.subheader("📊 View Attendance Records")
    
    # Filters
    col1, col2, col3 = st.columns(3)
    
    with col1:
        filter_date = st.date_input("Date", date.today())
    with col2:
        filter_dept = st.selectbox("Department", ["All"] + 
            ["Computer Science", "Engineering", "Business", "Arts", "Medicine", "Other"])
    with col3:
        search_name = st.text_input("Search by Name")
    
    # Get data
    date_str = filter_date.strftime("%Y-%m-%d")
    records = st.session_state.database.get_attendance_by_date(date_str)
    
    if records:
        # Filter by department
        if filter_dept != "All":
            records = [r for r in records if r.department == filter_dept]
        
        # Filter by name
        if search_name:
            records = [r for r in records if search_name.lower() in r.student_name.lower()]
        
        # Create DataFrame
        df = pd.DataFrame([{
            'Time': format_time(r.check_in_time),
            'Name': r.student_name,
            'ID': r.student_id,
            'Department': r.department,
            'Status': r.status,
            'Confidence': f"{r.confidence:.1%}"
        } for r in records])
        
        st.dataframe(df, use_container_width=True)
        
        # Summary
        summary = st.session_state.database.get_daily_summary(date_str)
        
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            st.metric("Total Present", summary.present)
        with col_s2:
            st.metric("Total Absent", summary.absent)
        with col_s3:
            st.metric("Attendance Rate", f"{summary.attendance_rate:.1f}%")
        
        # Export
        st.markdown("---")
        st.subheader("💾 Export Data")
        
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "Download CSV",
            csv,
            f"attendance_{date_str}.csv",
            "text/csv"
        )
        
    else:
        st.info("No attendance records found for the selected date.")

def show_manage_page():
    """Show student management interface"""
    initialize_components()
    
    st.subheader("👥 Manage Students")
    
    # Search
    search_id = st.text_input("Search by Student ID or Name")
    
    # Get all students
    students = st.session_state.database.get_all_students()
    
    if search_id:
        students = [s for s in students if 
                   search_id.lower() in s.student_id.lower() or 
                   search_id.lower() in s.name.lower()]
    
    # Display students
    if students:
        for student in students:
            with st.expander(f"{student.name} ({student.student_id})"):
                col1, col2, col3 = st.columns([2, 1, 1])
                
                with col1:
                    st.write(f"**Email:** {student.email or 'N/A'}")
                    st.write(f"**Department:** {student.department}")
                    st.write(f"**Year:** {student.year}")
                    st.write(f"