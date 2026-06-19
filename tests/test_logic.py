import sys
import os
import unittest
from unittest.mock import MagicMock

# Add root folder to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.invigilator import ExamProctor

class TestClassEyeLogic(unittest.TestCase):

    def test_attendance_status_calculation(self):
        """
        Test the mathematical threshold logic for attendance.
        In the SQLite module, total lectures is 38.
        Leaves > 6 triggers "Short Attendance Warning".
        """
        total_lectures = 38
        
        # Scenario A: Student attended 35 classes (3 leaves)
        present_count = 35
        leaves = total_lectures - present_count
        percentage = (present_count / total_lectures) * 100
        status = "Good" if leaves <= 6 else "Short Attendance Warning"
        
        self.assertEqual(leaves, 3)
        self.assertEqual(status, "Good")
        self.assertGreaterEqual(percentage, 80.0)

        # Scenario B: Student attended 30 classes (8 leaves)
        present_count = 30
        leaves = total_lectures - present_count
        percentage = (present_count / total_lectures) * 100
        status = "Good" if leaves <= 6 else "Short Attendance Warning"
        
        self.assertEqual(leaves, 8)
        self.assertEqual(status, "Short Attendance Warning")
        self.assertLess(percentage, 80.0)

    def test_proctoring_status_state_machine(self):
        """
        Test the transition of the proctoring status based on yaw and pitch.
        """
        proctor = ExamProctor()
        
        # Test case 1: Normal pose (looking straight)
        pose_good = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        status, violation_msg, duration = proctor.update_proctoring_status(
            pose_good, yaw_threshold=18.0, pitch_up_threshold=12.0, pitch_down_threshold=-30.0
        )
        self.assertEqual(status, "GREEN")
        self.assertIsNone(violation_msg)
        self.assertEqual(duration, 0.0)

        # Test case 2: Looking far left (yaw > threshold)
        pose_left = {"yaw": 25.0, "pitch": 0.0, "roll": 0.0}
        
        # First check triggers YELLOW (warning phase)
        status, violation_msg, duration = proctor.update_proctoring_status(
            pose_left, yaw_threshold=18.0, pitch_up_threshold=12.0, pitch_down_threshold=-30.0
        )
        self.assertEqual(status, "YELLOW")
        self.assertEqual(violation_msg, "Looking Left...")
        
        # Mock time forward to exceed red_zone_duration (default 1.5s)
        proctor.look_away_start_time = 1000.0  # mock start time
        
        # We manually call update with a simulated time difference by modifying current status checks or mock
        # Let's verify that when time elapsed > red_zone_duration, status is RED
        # We simulate the status by calling update with the start time mocked far in the past
        # Our update_proctoring_status reads time.time(). We can mock time.time.
        import time
        original_time = time.time
        time.time = lambda: 1005.0 # mock current time
        
        status, violation_msg, duration = proctor.update_proctoring_status(
            pose_left, yaw_threshold=18.0, pitch_up_threshold=12.0, pitch_down_threshold=-30.0,
            red_zone_duration=1.5
        )
        self.assertEqual(status, "RED")
        self.assertEqual(violation_msg, "Looking Left")
        self.assertEqual(duration, 5.0)  # 1005.0 - 1000.0
        
        # Restore time
        time.time = original_time

if __name__ == "__main__":
    unittest.main()
