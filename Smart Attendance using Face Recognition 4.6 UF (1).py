# src/utils.py
"""
Utility Functions for Smart Attendance System
"""

import os
import json
import base64
from pathlib import Path
from datetime import datetime, date
from typing import Any, Dict, List
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import cv2

# Create necessary directories
APP_DIRS = ['models', 'data', 'known_faces', 'static', 'logs', 'uploads']

for dir_name in APP_DIRS:
    Path(dir_name).mkdir(parents=True, exist_ok=True)

def get_timestamp() -> str:
    """Get current timestamp"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_date_string() -> str:
    """Get current date as string"""
    return datetime.now().strftime("%Y-%m-%d")

def format_time(time_str: str) -> str:
    """Format time string"""
    try:
        dt = datetime.strptime(time_str, "%H:%M:%S")
        return dt.strftime("%I:%M %p")
    except:
        return time_str

def create_session_state(key: str, default_value: Any = None):
    """Initialize session state variable"""
    if key not in st.session_state:
        st.session_state[key] = default_value

def save_json(data: Any, filepath: str):
    """Save data to JSON file"""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)

def load_json(filepath: str) -> Any:
    """Load data from JSON file"""
    if not Path(filepath).exists():
        return None
    with open(filepath, 'r') as f:
        return json.load(f)

def image_to_base64(image_path: str) -> str:
    """Convert image to base64 string"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

def base64_to_image(base64_string: str) -> np.ndarray:
    """Convert base64 string to image"""
    encoded_data = base64_string.split(',')[1] if ',' in base64_string else base64_string
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

def pil_to_cv2(image) -> np.ndarray:
    """Convert PIL image to OpenCV format"""
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

def cv2_to_pil(image: np.ndarray):
    """Convert OpenCV image to PIL format"""
    from PIL import Image
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

def plot_attendance_trends(df: pd.DataFrame, date_col: str = 'date', 
                           value_col: str = 'present_count') -> go.Figure:
    """Plot attendance trends"""
    fig = px.line(
        df, 
        x=date_col, 
        y=value_col,
        markers=True,
        title='Daily Attendance Trend',
        labels={date_col: 'Date', value_col: 'Present Students'}
    )
    fig.update_traces(line_color='#1f77b4', line_width=2)
    return fig

def plot_department_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot department-wise attendance distribution"""
    fig = px.pie(
        df, 
        values='present', 
        names='department',
        title='Attendance by Department',
        hole=0.4
    )
    return fig

def plot_weekly_comparison(weekly_data: Dict[str, int]) -> go.Figure:
    """Plot weekly attendance comparison"""
    fig = go.Figure(data=[
        go.Bar(
            x=list(weekly_data.keys()),
            y=list(weekly_data.values()),
            marker_color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        )
    ])
    fig.update_layout(
        title='Weekly Attendance Comparison',
        xaxis_title='Day',
        yaxis_title='Present Students'
    )
    return fig

def get_attendance_color(rate: float) -> str:
    """Get color based on attendance rate"""
    if rate >= 90:
        return '#2ecc71'  # Green
    elif rate >= 75:
        return '#f1c40f'  # Yellow
    elif rate >= 60:
        return '#e67e22'  # Orange
    else:
        return '#e74c3c'  # Red

def validate_student_id(student_id: str) -> bool:
    """Validate student ID format"""
    import re
    pattern = r'^[A-Za-z0-9_-]{3,20}$'
    return bool(re.match(pattern, student_id))

def validate_email(email: str) -> bool:
    """Validate email format"""
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))

def truncate_text(text: str, max_length: int = 50) -> str:
    """Truncate text with ellipsis"""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + '...'

def class_to_css_class(css_class: str) -> str:
    """Convert class name to CSS class string"""
    return f"st.{css_class}"

def generate_report_card(summary: Dict) -> str:
    """Generate HTML report card"""
    return f"""
    <div style="
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    ">
        <h3 style="margin: 0 0 10px 0;">📊 {summary.get('title', 'Attendance Report')}</h3>
        <p style="margin: 5px 0;">Date: {summary.get('date', '')}</p>
        <p style="margin: 5px 0;">Present: {summary.get('present', 0)} / {summary.get('total', 0)}</p>
        <p style="margin: 5px 0;">Rate: {summary.get('rate', 0):.1f}%</p>
    </div>
    """

class Logger:
    """Simple logging class"""
    
    def __init__(self, log_file: str = "logs/app.log"):
        self.log_file = log_file
    
    def log(self, message: str, level: str = "INFO"):
        """Log a message"""
        timestamp = get_timestamp()
        log_entry = f"[{timestamp}] [{level}] {message}\n"
        
        with open(self.log_file, 'a') as f:
            f.write(log_entry)
        
        if level == "ERROR":
            st.error(message)
        elif level == "WARNING":
            st.warning(message)
        elif level == "SUCCESS":
            st.success(message)

# Initialize logger
logger = Logger()