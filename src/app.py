import os
import sys
import time
from datetime import datetime

# Add root folder to sys.path for robust imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import streamlit as st
import pandas as pd

from src.database import (
    init_db, add_student, get_all_students, log_attendance,
    get_attendance_summary, log_violation, get_recent_violations,
    get_student_by_id
)
from src.attendance import FaceRecognizer
from src.invigilator import ExamProctor
from src.email_service import (
    send_short_attendance_email, send_exam_violation_warning, get_email_logs
)
from src.inference import WebcamVideoStream

# Initialize DB on start
init_db()

# Page configuration
st.set_page_config(
    page_title="ClassEye: AI Attendance & Exam Proctor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Dark Theme & Aesthetics)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Title Banner with Sleek Gradient */
    .title-banner {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    .title-banner h1 {
        margin: 0;
        font-weight: 700;
        font-size: 2.5rem;
        letter-spacing: -0.5px;
    }
    
    .title-banner p {
        margin: 0.5rem 0 0 0;
        font-weight: 300;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    /* Stat Cards */
    .metric-card {
        background-color: #1e2430;
        border: 1px solid #2e3748;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #4a5568;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #63b3ed;
        margin-bottom: 0.2rem;
    }
    
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #a0aec0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Custom Badges */
    .status-badge {
        padding: 0.4rem 0.8rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        text-transform: uppercase;
        display: inline-block;
    }
    
    .badge-good {
        background-color: rgba(72, 187, 120, 0.2);
        color: #48bb78;
        border: 1px solid #48bb78;
    }
    
    .badge-warning {
        background-color: rgba(229, 62, 62, 0.2);
        color: #e53e3e;
        border: 1px solid #e53e3e;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load AI models lazily to speed up startup
@st.cache_resource
def load_models():
    try:
        recognizer = FaceRecognizer()
        proctor = ExamProctor()
        return recognizer, proctor
    except Exception as e:
        st.error(f"Error loading computer vision models: {e}")
        return None, None

recognizer, proctor = load_models()

# App Header
st.markdown("""
<div class="title-banner">
    <h1>🎓 ClassEye System</h1>
    <p>AI-Powered Face Attendance & Smart Exam Proctoring (CS-4059)</p>
</div>
""", unsafe_allow_html=True)

# Fetch stats for metric cards
try:
    students_list = get_all_students()
    attendance_summary = get_attendance_summary()
    recent_violations = get_recent_violations(limit=10)
    
    total_registered = len(students_list)
    short_count = sum(1 for s in attendance_summary if s["status"] != "Good")
    avg_attendance = np.mean([s["percentage"] for s in attendance_summary]) if attendance_summary else 0.0
    total_violations = len(recent_violations)
except Exception as e:
    total_registered = 0
    short_count = 0
    avg_attendance = 0.0
    total_violations = 0

# Dashboard Metric Row
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{total_registered}</div>
        <div class="metric-label">Registered Students</div>
    </div>
    """, unsafe_allow_html=True)
with m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: #f56565;">{short_count}</div>
        <div class="metric-label">Short Attendance</div>
    </div>
    """, unsafe_allow_html=True)
with m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: #48bb78;">{avg_attendance:.1f}%</div>
        <div class="metric-label">Avg Attendance</div>
    </div>
    """, unsafe_allow_html=True)
with m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: #ecc94b;">{total_violations}</div>
        <div class="metric-label">Violations Logged</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# Sidebar configuration
st.sidebar.title("🎛️ Control Panel")
app_mode = st.sidebar.radio(
    "Choose Mode",
    ["Dashboard & Records", "Smart Face Attendance", "Smart Invigilator Proctoring", "Register New Student"]
)

# Shared Webcam source index
webcam_src = st.sidebar.number_input("Webcam Device Index", min_value=0, max_value=5, value=0, step=1)

# Sidebar Rule Summary Card
st.sidebar.markdown("""
---
### 📋 Rules Engine Summary
* **Total Lectures**: 38 Classes
* **Required Attendance**: 80% (min 31 present)
* **Leaves Allowed**: Max 6 leaves
* **Violation Alert**: Suspected cheating if look-away > 1.5 seconds or face missing > 2.0 seconds.
""")

# ==========================================
# MODE 1: Dashboard & Records
# ==========================================
if app_mode == "Dashboard & Records":
    st.header("📊 Class Attendance & Proctoring Records")
    
    tab1, tab2, tab3 = st.tabs(["Attendance Ledger", "Proctoring Logs", "Outbound Email Logs"])
    
    with tab1:
        st.subheader("Attendance Status (38 Lecture Cycle)")
        if not attendance_summary:
            st.info("No students registered yet. Go to 'Register New Student' page to start.")
        else:
            # Transform summary into a dataframe for display
            df_attendance = pd.DataFrame(attendance_summary)
            df_display = df_attendance[["name", "email", "present_count", "leaves", "percentage", "status"]].copy()
            df_display.columns = ["Name", "Email Address", "Lectures Present", "Absences / Leaves", "Attendance %", "Academic Status"]
            
            # Format and display
            st.dataframe(df_display, use_container_width=True, hide_index=True)
            
            # Button to send warnings to short attendance students
            st.write("")
            if st.button("📧 Run Attendance Audit & Email Warnings"):
                sent_count = 0
                for stud in attendance_summary:
                    if stud["status"] != "Good":
                        send_short_attendance_email(stud["name"], stud["email"], stud["leaves"], stud["percentage"])
                        sent_count += 1
                if sent_count > 0:
                    st.success(f"Audit completed! Warning notices written to data logs for {sent_count} short attendance students.")
                else:
                    st.success("Audit completed! All student attendance levels are within acceptable limits (>= 80%).")
                    
    with tab2:
        st.subheader("Recent Proctoring violations")
        if not recent_violations:
            st.info("No cheating violations logged. The classroom is clean!")
        else:
            df_violation = pd.DataFrame(recent_violations)
            df_v_display = df_violation[["name", "email", "violation_type", "timestamp", "duration"]].copy()
            df_v_display.columns = ["Student Name", "Email Address", "Violation Type", "Timestamp", "Duration (sec)"]
            st.dataframe(df_v_display, use_container_width=True, hide_index=True)
            
    with tab3:
        st.subheader("Simulated Email Sent History")
        logs = get_email_logs()
        if not logs:
            st.info("No emails sent yet. Generate warnings by running the attendance audit or triggering proctor violations.")
        else:
            for i, email in enumerate(reversed(logs)):
                with st.expander(f"✉️ {email['subject']} (To: {email['to_email']}) - {email['timestamp'][:19]}"):
                    st.markdown(f"**To**: {email['to_name']} ({email['to_email']})")
                    st.markdown(f"**Date**: {email['timestamp']}")
                    st.markdown(f"**Subject**: {email['subject']}")
                    st.markdown("---")
                    st.text(email["body"])

# ==========================================
# MODE 2: Smart Face Attendance
# ==========================================
elif app_mode == "Smart Face Attendance":
    st.header("📸 Real-Time Face Attendance Scanner")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("Session Configuration")
        # Select current lecture number
        lecture_num = st.number_input("Lecture Number (1 - 38)", min_value=1, max_value=38, value=1, step=1)
        st.info(f"Scanning will mark identified students present for Lecture #{lecture_num}.")
        
        # Load registered students encodings from DB
        registered_students = get_all_students()
        st.write(f"Registered Students Database: **{len(registered_students)} profiles**")
        
        # Track marked present in current session
        session_marked = st.empty()
        session_marked.write("Marked present in this scanner session: **None**")
        
    with col1:
        st.write("Turn on the camera to start scanning students. The system scans at low latency, matches coordinates, and updates databases.")
        
        run_camera = st.checkbox("Toggle Webcam Feed")
        
        if run_camera:
            if recognizer is None:
                st.error("Face recognizer model failed to load. Please check logs.")
            else:
                # Open webcam thread
                video_stream = WebcamVideoStream(src=int(webcam_src))
                video_stream.start()
                
                # Placeholder for frame display
                frame_placeholder = st.empty()
                
                marked_present_names = []
                frame_count = 0
                last_matches = []
                
                while run_camera:
                    grabbed, frame = video_stream.read()
                    if not grabbed or frame is None:
                        st.warning("Failed to grab frame from webcam. Checking connection...")
                        time.sleep(0.5)
                        continue
                        
                    h, w, _ = frame.shape
                    
                    # Run recognition periodically (every 8 frames) for performance optimization (frame skipping)
                    if frame_count % 8 == 0:
                        last_matches = recognizer.get_face_embeddings(frame)
                        
                    # Process and draw overlays
                    for box, encoding, _ in last_matches:
                        x1, y1, x2, y2 = box
                        
                        # Match face against DB
                        student_id, name, score = recognizer.match_face(encoding, registered_students)
                        
                        if student_id is not None:
                            color = (0, 255, 0) # Green for matched
                            label = f"{name} ({score:.2f})"
                            
                            # Log attendance in database
                            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            success = log_attendance(student_id, lecture_num, now_str)
                            if success:
                                st.toast(f"Marked Present: {name} for Lecture {lecture_num}!", icon="✅")
                                if name not in marked_present_names:
                                    marked_present_names.append(name)
                        else:
                            color = (0, 0, 255) # Red for unknown
                            label = f"Unknown"
                            
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        # Draw label background
                        cv2.rectangle(frame, (x1, y1 - 25), (x2, y1), color, -1)
                        cv2.putText(frame, label, (x1 + 5, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Draw video frame
                    # Convert BGR to RGB for Streamlit rendering
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                    
                    # Update session marked list
                    if marked_present_names:
                        session_marked.write(f"Marked present in this scanner session:\n" + "\n".join([f"* **{n}**" for n in marked_present_names]))
                        
                    frame_count += 1
                    time.sleep(0.03) # Limit UI loop rate
                    
                # Clean up webcam thread
                video_stream.stop()
                st.info("Webcam feed stopped.")

# ==========================================
# MODE 3: Smart Invigilator Proctoring
# ==========================================
elif app_mode == "Smart Invigilator Proctoring":
    st.header("👁️ AI Exam Invigilator & Proctor")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("Proctoring Config & Fallbacks")
        
        mode = st.radio("Input Source", ["Webcam", "Demo Simulator"])
        
        yaw_t = st.slider("Yaw Threshold (Look Left/Right Degrees)", 10.0, 30.0, 18.0, 1.0)
        pitch_up_t = st.slider("Pitch Up Threshold (Look Up Degrees)", 5.0, 25.0, 12.0, 1.0)
        pitch_down_t = st.slider("Pitch Down Threshold (Look Down Degrees)", -45.0, -15.0, -30.0, 1.0)
        
        # Dropdown to select which student is taking the exam (for logging violations)
        registered_students = get_all_students()
        if registered_students:
            student_options = {s["name"]: s for s in registered_students}
            selected_student_name = st.selectbox("Assign Exam Candidate", list(student_options.keys()))
            selected_student = student_options[selected_student_name]
        else:
            st.warning("Please register a student first to log violation histories.")
            selected_student = None
            
        st.write("---")
        st.markdown("**Status Board**")
        status_box = st.empty()
        status_box.markdown("<div style='background-color:#1c2331; padding:20px; border-radius:8px; border: 1px solid #2e3748; text-align:center;'><h3 style='color:#a0aec0; margin:0;'>STANDBY</h3></div>", unsafe_allow_html=True)
        
    with col1:
        st.write("The AI Invigilator tracks facial landmarks and measures head orientations. If the candidate looks left or right at another desk, or looks straight up/around for longer than 1.5 seconds, they go to the Red Zone.")
        
        if mode == "Webcam":
            run_proc = st.checkbox("Toggle Invigilator Feed")
            
            if run_proc:
                if proctor is None:
                    st.error("Proctoring model failed to load. Please check logs.")
                else:
                    video_stream = WebcamVideoStream(src=int(webcam_src))
                    video_stream.start()
                    
                    frame_placeholder = st.empty()
                    
                    # Track violations logged in current UI session
                    current_violation_type = None
                    last_logged_time = 0.0
                    
                    while run_proc:
                        grabbed, frame = video_stream.read()
                        if not grabbed or frame is None:
                            st.warning("Failed to grab frame from webcam. Reconnecting...")
                            time.sleep(0.5)
                            continue
                            
                        # Estimate head pose using MTCNN landmarks if available
                        h, w, _ = frame.shape
                        matches = recognizer.get_face_embeddings(frame)
                        face_landmarks = None
                        if matches:
                            face_landmarks = matches[0][2]
                        pose_data, landmarks = proctor.estimate_head_pose(face_landmarks, w, h)
                        
                        # Update status (looks away logic)
                        status, violation_msg, duration = proctor.update_proctoring_status(
                            pose_data, 
                            yaw_threshold=yaw_t, 
                            pitch_up_threshold=pitch_up_t,
                            pitch_down_threshold=pitch_down_t
                        )
                        
                        # Trigger alert on RED status
                        if status == "RED":
                            color_style = "background-color:rgba(229,62,62,0.25); border: 2px solid #e53e3e; color:#e53e3e;"
                            status_box.markdown(f"<div style='{color_style} padding:20px; border-radius:8px; text-align:center;'><h2 style='margin:0;'>⚠️ RED ZONE</h2><p style='margin:5px 0 0 0; font-weight:600;'>Suspected Cheating: {violation_msg} ({duration:.1f}s)</p></div>", unsafe_allow_html=True)
                            
                            # Log violation once per incident
                            if selected_student and (time.time() - last_logged_time > 5.0 or current_violation_type != violation_msg):
                                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                log_violation(selected_student["id"], violation_msg or "Suspicious Movement", timestamp, round(duration, 1))
                                send_exam_violation_warning(selected_student["name"], selected_student["email"], violation_msg or "Looking Away", timestamp)
                                st.toast(f"RED ALERT: Proctor violation logged for {selected_student['name']}!", icon="🚨")
                                last_logged_time = time.time()
                                current_violation_type = violation_msg
                        elif status == "YELLOW":
                            color_style = "background-color:rgba(229,180,62,0.25); border: 2px solid #dd6b20; color:#dd6b20;"
                            status_box.markdown(f"<div style='{color_style} padding:20px; border-radius:8px; text-align:center;'><h2 style='margin:0;'>⚠️ WARNING</h2><p style='margin:5px 0 0 0; font-weight:600;'>{violation_msg}</p></div>", unsafe_allow_html=True)
                        else:
                            color_style = "background-color:rgba(72,187,120,0.25); border: 2px solid #38a169; color:#38a169;"
                            status_box.markdown(f"<div style='{color_style} padding:20px; border-radius:8px; text-align:center;'><h2 style='margin:0;'>✅ GREEN ZONE</h2><p style='margin:5px 0 0 0; font-weight:600;'>Focused on Paper</p></div>", unsafe_allow_html=True)
                            current_violation_type = None
                            
                        # Draw visual overlay on camera frame
                        frame_overlay = proctor.draw_proctoring_overlay(frame, pose_data, landmarks, status, violation_msg)
                        
                        # Render frame
                        frame_rgb = cv2.cvtColor(frame_overlay, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                        
                        time.sleep(0.03) # Cap rate
                        
                    video_stream.stop()
                    st.info("Invigilator stopped.")
                    status_box.markdown("<div style='background-color:#1c2331; padding:20px; border-radius:8px; border: 1px solid #2e3748; text-align:center;'><h3 style='color:#a0aec0; margin:0;'>STANDBY</h3></div>", unsafe_allow_html=True)
                    
        else: # Demo Simulator Mode
            st.write("Drag the sliders below to simulate head orientations. This demonstrates how the proctor detects yaw/pitch shifts and fires warnings and alerts.")
            
            sim_yaw = st.slider("Simulate Yaw (Left / Right Rotation)", -45, 45, 0, 1)
            sim_pitch = st.slider("Simulate Pitch (Up / Down Rotation)", -45, 45, 0, 1)
            
            # Setup a mock pose_data dict
            pose_data = {"yaw": float(sim_yaw), "pitch": float(sim_pitch), "roll": 0.0}
            
            # Create a simple representation of a face direction using drawing
            w, h = 640, 480
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            # Draw face outline
            cv2.circle(frame, (w//2, h//2), 100, (200, 200, 200), 2)
            # Draw eyes
            cv2.circle(frame, (w//2 - 40, h//2 - 20), 10, (200, 200, 200), -1)
            cv2.circle(frame, (w//2 + 40, h//2 - 20), 10, (200, 200, 200), -1)
            # Draw nose tip center
            nose_center = (w//2, h//2)
            
            # Project vector endpoint based on sliders
            yaw_rad = np.radians(sim_yaw)
            pitch_rad = np.radians(sim_pitch)
            length = 90
            dx = int(length * np.sin(yaw_rad))
            dy = int(-length * np.sin(pitch_rad))
            
            # Draw nose line
            cv2.line(frame, nose_center, (w//2 + dx, h//2 + dy), (255, 255, 0), 4)
            cv2.circle(frame, (w//2 + dx, h//2 + dy), 7, (255, 255, 0), -1)
            
            # Process status
            status, violation_msg, duration = proctor.update_proctoring_status(
                pose_data, 
                yaw_threshold=yaw_t, 
                pitch_up_threshold=pitch_up_t,
                pitch_down_threshold=pitch_down_t,
                red_zone_duration=0.5 # Fast response for simulator
            )
            
            if status == "RED":
                color_style = "background-color:rgba(229,62,62,0.25); border: 2px solid #e53e3e; color:#e53e3e;"
                status_box.markdown(f"<div style='{color_style} padding:20px; border-radius:8px; text-align:center;'><h2 style='margin:0;'>⚠️ RED ZONE</h2><p style='margin:5px 0 0 0; font-weight:600;'>Suspected Cheating: {violation_msg} (Duration: 0.5s+)</p></div>", unsafe_allow_html=True)
                
                # Mock log violation
                if selected_student and st.button("Trigger Mock Cheating Violation Log"):
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    log_violation(selected_student["id"], violation_msg or "Looking Away", timestamp, 1.2)
                    send_exam_violation_warning(selected_student["name"], selected_student["email"], violation_msg or "Looking Away", timestamp)
                    st.toast(f"Mock violation logged for {selected_student['name']}!", icon="🚨")
            elif status == "YELLOW":
                color_style = "background-color:rgba(229,180,62,0.25); border: 2px solid #dd6b20; color:#dd6b20;"
                status_box.markdown(f"<div style='{color_style} padding:20px; border-radius:8px; text-align:center;'><h2 style='margin:0;'>⚠️ WARNING</h2><p style='margin:5px 0 0 0; font-weight:600;'>{violation_msg}</p></div>", unsafe_allow_html=True)
            else:
                color_style = "background-color:rgba(72,187,120,0.25); border: 2px solid #38a169; color:#38a169;"
                status_box.markdown(f"<div style='{color_style} padding:20px; border-radius:8px; text-align:center;'><h2 style='margin:0;'>✅ GREEN ZONE</h2><p style='margin:5px 0 0 0; font-weight:600;'>Focused on Paper</p></div>", unsafe_allow_html=True)
            
            # Draw proctoring overlays
            frame_overlay = proctor.draw_proctoring_overlay(frame, pose_data, None, status, violation_msg)
            
            # Display simulator output
            st.image(frame_overlay, channels="RGB", use_container_width=True)

# ==========================================
# MODE 4: Register New Student
# ==========================================
elif app_mode == "Register New Student":
    st.header("📝 Student Registration Portal")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Enrollment Form")
        name = st.text_input("Full Name")
        email = st.text_input("Email Address")
        
        st.write("")
        st.markdown("**Face Image Source**")
        img_source = st.radio("Select Image Input", ["Webcam Snapshot", "Upload Image File"])
        
        img_file = None
        if img_source == "Upload Image File":
            img_file = st.file_uploader("Upload Portrait Photo (JPG/PNG)", type=["jpg", "jpeg", "png"])
            
        st.info("Make sure the subject is facing directly forward with clear lighting and no sunglasses.")
        
    with col2:
        st.subheader("Registration Preview")
        
        captured_image = None
        
        if img_source == "Webcam Snapshot":
            # Streamlit camera input widget
            camera_image = st.camera_input("Capture Student Photo")
            if camera_image:
                file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
                captured_image = cv2.imdecode(file_bytes, 1)
        else:
            if img_file:
                file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
                captured_image = cv2.imdecode(file_bytes, 1)
                st.image(img_file, caption="Uploaded Portrait", use_container_width=True)
                
        # Register Button trigger
        if st.button("🚀 Register Student Face Profile"):
            if not name.strip() or not email.strip():
                st.error("Name and Email fields are required!")
            elif captured_image is None:
                st.error("Please capture or upload a portrait face image first!")
            elif recognizer is None:
                st.error("Face Recognizer is initializing. Please try again in a few seconds.")
            else:
                with st.spinner("Extracting face embeddings and creating record..."):
                    # Detect and extract embeddings
                    matches = recognizer.get_face_embeddings(captured_image)
                    
                    if not matches:
                        st.error("No face detected in the image! Adjust lighting and position.")
                    elif len(matches) > 1:
                        st.error("Multiple faces detected! Please ensure only one person is in the frame.")
                    else:
                        box, encoding, _ = matches[0]
                        
                        try:
                            # Save face image to disk
                            faces_dir = os.path.join("data", "faces")
                            os.makedirs(faces_dir, exist_ok=True)
                            
                            sanitized_name = "".join(c for c in name if c.isalnum() or c in (" ", "_", "-")).strip().replace(" ", "_")
                            face_img_filename = f"{sanitized_name}_{int(time.time())}.jpg"
                            face_img_path = os.path.join(faces_dir, face_img_filename)
                            
                            # Save the full image
                            cv2.imwrite(face_img_path, captured_image)
                            
                            # Add student to SQLite
                            add_student(name, email, encoding)
                            
                            st.success(f"Successfully registered student **{name}**!")
                            st.toast(f"Registered {name} ({email})", icon="✅")
                            time.sleep(1.0)
                            st.rerun()
                        except Exception as ex:
                            st.error(f"Error registering student: {ex}")
