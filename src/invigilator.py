import cv2
import numpy as np
import time
from typing import Tuple, Dict, Any, Optional, List

class ExamProctor:
    def __init__(self):
        """
        Initialize the MTCNN-based head pose estimator.
        """
        # 3D generic face model coordinates for the 5 MTCNN landmarks (standard values in mm)
        self.model_points = np.array([
            (-225.0, 170.0, -135.0),     # Left eye
            (225.0, 170.0, -135.0),      # Right eye
            (0.0, 0.0, 0.0),             # Nose tip
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ], dtype="double")
        
        # Timing variables for violation tracking
        self.look_away_start_time: Optional[float] = None
        self.no_face_start_time: Optional[float] = None
        self.current_status = "GREEN"
        
        # Total durations of violations
        self.total_look_away_time = 0.0
        self.total_no_face_time = 0.0

    def estimate_head_pose(
        self, 
        landmarks_5: Optional[np.ndarray], 
        w: int, 
        h: int
    ) -> Tuple[Optional[Dict[str, float]], Optional[np.ndarray]]:
        """
        Estimate head pose (yaw, pitch, roll) using 5-point facial landmarks from MTCNN.
        
        Args:
            landmarks_5: Array of shape [5, 2] containing coordinates.
            w: Width of the frame.
            h: Height of the frame.
            
        Returns:
            Tuple of:
            - Dict containing 'yaw', 'pitch', 'roll' (in degrees), or None if no face detected.
            - 2D landmark coordinates mapped on the face (for plotting), or None.
        """
        if landmarks_5 is None or len(landmarks_5) < 5:
            return None, None
            
        # Ensure we have double/float type for cv2.solvePnP
        image_points = np.array(landmarks_5, dtype="double")
        
        # Camera intrinsic parameters
        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")
        
        # Assuming no lens distortion
        dist_coeffs = np.zeros((4, 1))
        
        # Solve PNP using 5 keypoints
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, 
            image_points, 
            camera_matrix, 
            dist_coeffs, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            return None, None
            
        # Get rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        
        # Calculate Euler angles (pitch, yaw, roll)
        sy = np.sqrt(rotation_matrix[0,0]**2 + rotation_matrix[1,0]**2)
        singular = sy < 1e-6
        
        if not singular:
            x = np.arctan2(rotation_matrix[2,1], rotation_matrix[2,2])
            y = np.arctan2(-rotation_matrix[2,0], sy)
            z = np.arctan2(rotation_matrix[1,0], rotation_matrix[0,0])
        else:
            x = np.arctan2(-rotation_matrix[1,2], rotation_matrix[1,1])
            y = np.arctan2(-rotation_matrix[2,0], sy)
            z = 0
            
        # Convert radians to degrees
        pitch = np.degrees(x)
        yaw = np.degrees(y)
        roll = np.degrees(z)
        
        # Format pose data
        pose_data = {
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "roll": round(roll, 2)
        }
        
        return pose_data, image_points

    def update_proctoring_status(
        self, 
        pose_data: Optional[Dict[str, float]], 
        yaw_threshold: float = 18.0, 
        pitch_up_threshold: float = 12.0, 
        pitch_down_threshold: float = -30.0,
        red_zone_duration: float = 1.5,
        no_face_duration: float = 2.0
    ) -> Tuple[str, Optional[str], float]:
        """
        Update and return proctoring status, violation warning messages, and violation duration.
        """
        current_time = time.time()
        
        # CASE 1: Face is NOT detected
        if pose_data is None:
            self.look_away_start_time = None
            if self.no_face_start_time is None:
                self.no_face_start_time = current_time
                
            elapsed = current_time - self.no_face_start_time
            if elapsed >= no_face_duration:
                self.current_status = "RED"
                return "RED", "No Student Detected", elapsed
            else:
                self.current_status = "YELLOW"
                return "YELLOW", "Face detection lost...", elapsed
                
        # Face is detected, reset no_face timer
        self.no_face_start_time = None
        
        # Extract angles
        yaw = pose_data["yaw"]
        pitch = pose_data["pitch"]
        
        is_looking_away = False
        violation_type = None
        
        if yaw > yaw_threshold:
            is_looking_away = True
            violation_type = "Looking Left"  # From webcam view perspective
        elif yaw < -yaw_threshold:
            is_looking_away = True
            violation_type = "Looking Right" # From webcam view perspective
        elif pitch > pitch_up_threshold:
            is_looking_away = True
            violation_type = "Looking Up/Around"
        elif pitch < pitch_down_threshold:
            is_looking_away = True
            violation_type = "Looking Down (Suspicious)"
            
        # Update look away timers
        if is_looking_away:
            if self.look_away_start_time is None:
                self.look_away_start_time = current_time
                
            elapsed = current_time - self.look_away_start_time
            
            if elapsed >= red_zone_duration:
                self.current_status = "RED"
                return "RED", violation_type, elapsed
            else:
                self.current_status = "YELLOW"
                return "YELLOW", f"{violation_type}...", elapsed
        else:
            # Student is focused, reset timer
            self.look_away_start_time = None
            self.current_status = "GREEN"
            return "GREEN", None, 0.0
            
    def draw_proctoring_overlay(
        self, 
        frame: np.ndarray, 
        pose_data: Optional[Dict[str, float]], 
        landmarks: Optional[np.ndarray], 
        status: str, 
        violation_msg: Optional[str]
    ) -> np.ndarray:
        """
        Draw visual indicators on the frame.
        """
        overlay = frame.copy()
        h, w, _ = frame.shape
        
        # Color based on status
        if status == "GREEN":
            color = (0, 255, 0)      # Green
        elif status == "YELLOW":
            color = (0, 255, 255)    # Yellow
        else:
            color = (0, 0, 255)      # Red
            
        # Draw status text banner at the top
        cv2.rectangle(overlay, (0, 0), (w, 50), (30, 30, 30), -1)
        status_text = f"PROCTORING STATUS: {status}"
        if violation_msg:
            status_text += f" | WARNING: {violation_msg}"
        cv2.putText(overlay, status_text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw visual cues if landmarks are present
        if landmarks is not None and pose_data is not None:
            # Draw landmarks (eyes, nose, mouth corners)
            for pt in landmarks:
                cv2.circle(overlay, tuple(pt.astype(int)), 4, color, -1)
                
            # Nose tip is index 2 in MTCNN landmarks list: Left Eye (0), Right Eye (1), Nose (2)
            nose = tuple(landmarks[2].astype(int))
            
            # Simple box around landmarks
            x_min = int(min(landmarks[:, 0])) - 30
            y_min = int(min(landmarks[:, 1])) - 30
            x_max = int(max(landmarks[:, 0])) + 30
            y_max = int(max(landmarks[:, 1])) + 30
            
            # Clamp boundaries
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(w, x_max), min(h, y_max)
            
            cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), color, 2)
            
            # Draw nose pointer (direction line)
            # Project a line from the nose forward based on yaw & pitch
            yaw_rad = np.radians(pose_data["yaw"])
            pitch_rad = np.radians(pose_data["pitch"])
            
            length = 80
            dx = int(length * np.sin(yaw_rad))
            dy = int(-length * np.sin(pitch_rad))
            
            pointer_end = (nose[0] + dx, nose[1] + dy)
            cv2.line(overlay, nose, pointer_end, (255, 255, 0), 3)
            cv2.circle(overlay, pointer_end, 5, (255, 255, 0), -1)
            
            # Display yaw, pitch, roll
            info_text = f"Yaw: {pose_data['yaw']} | Pitch: {pose_data['pitch']} | Roll: {pose_data['roll']}"
            cv2.putText(overlay, info_text, (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
        return overlay
