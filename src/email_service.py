import os
import json
from datetime import datetime
from typing import Dict, Any, List

LOG_PATH = os.path.join("data", "email_sent_log.json")

def send_short_attendance_email(student_name: str, student_email: str, leaves: int, percentage: float) -> Dict[str, Any]:
    """
    Simulate sending a warning email to a student whose attendance is short.
    Writes the email log to data/email_sent_log.json.
    
    Args:
        student_name: Name of the student.
        student_email: Email address of the student.
        leaves: Number of leaves taken.
        percentage: Student's attendance percentage.
        
    Returns:
        The simulated email object.
    """
    subject = "URGENT: Short Attendance Notice - CS-4059"
    body = (
        f"Dear {student_name},\n\n"
        f"This is an automated notice regarding your attendance status in CS-4059: Fundamentals of Computer Vision.\n\n"
        f"According to our records, your current attendance is {percentage}% with {leaves} leaves/absences.\n"
        f"As per the course rules, a minimum of 80% attendance is required and only 6 leaves are acceptable. "
        f"You have exceeded this limit, and your attendance is currently SHORT.\n\n"
        f"Please contact the instructor immediately to discuss your status.\n\n"
        f"Best regards,\n"
        f"ClassEye Academic Monitor System"
    )
    
    email_entry = {
        "timestamp": datetime.now().isoformat(),
        "type": "SHORT_ATTENDANCE",
        "to_email": student_email,
        "to_name": student_name,
        "subject": subject,
        "body": body
    }
    
    _log_email(email_entry)
    return email_entry

def send_exam_violation_warning(student_name: str, student_email: str, violation_type: str, timestamp: str) -> Dict[str, Any]:
    """
    Simulate sending a warning email to a student for an exam violation.
    Writes the email log to data/email_sent_log.json.
    """
    subject = "WARNING: Exam Integrity Violation Logged - CS-4059"
    body = (
        f"Dear {student_name},\n\n"
        f"This is a formal warning that a proctoring violation was detected during the ongoing exam on {timestamp}.\n\n"
        f"Violation Type: {violation_type}\n\n"
        f"Our AI Invigilator system detected that you were looking away from your exam paper/screen. "
        f"Please focus strictly on your paper. Repeated violations will result in automated disqualification.\n\n"
        f"Best regards,\n"
        f"ClassEye AI Invigilator"
    )
    
    email_entry = {
        "timestamp": datetime.now().isoformat(),
        "type": "EXAM_VIOLATION",
        "to_email": student_email,
        "to_name": student_name,
        "subject": subject,
        "body": body
    }
    
    _log_email(email_entry)
    return email_entry

def _log_email(email_entry: Dict[str, Any]) -> None:
    """
    Append an email log entry to data/email_sent_log.json.
    """
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    
    logs: List[Dict[str, Any]] = []
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH, "r") as f:
                logs = json.load(f)
        except json.JSONDecodeError:
            logs = []
            
    logs.append(email_entry)
    
    with open(LOG_PATH, "w") as f:
        json.dump(logs, f, indent=4)

def get_email_logs() -> List[Dict[str, Any]]:
    """
    Retrieve all simulated email logs.
    """
    if not os.path.exists(LOG_PATH):
        return []
    try:
        with open(LOG_PATH, "r") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return []
