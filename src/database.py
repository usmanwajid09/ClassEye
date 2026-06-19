import sqlite3
import json
import os
from typing import List, Dict, Any, Tuple, Optional

DB_PATH = os.path.join("data", "database.db")

def get_db_connection() -> sqlite3.Connection:
    """
    Establish a connection to the SQLite database.
    Creates the data/ directory if it doesn't exist.
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db() -> None:
    """
    Initialize the database tables: students, attendance, and violations.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Enable foreign keys
    cursor.execute("PRAGMA foreign_keys = ON;")
    
    # Create students table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        encoding TEXT NOT NULL
    );
    """)
    
    # Create attendance table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER NOT NULL,
        lecture_num INTEGER NOT NULL CHECK(lecture_num BETWEEN 1 AND 38),
        date TEXT NOT NULL,
        FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE,
        UNIQUE (student_id, lecture_num)
    );
    """)
    
    # Create violations table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS violations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER NOT NULL,
        violation_type TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        duration REAL NOT NULL,
        FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE
    );
    """)
    
    conn.commit()
    conn.close()

def add_student(name: str, email: str, encoding: List[float]) -> int:
    """
    Add a new student record to the database.
    
    Args:
        name: Name of the student.
        email: Email address of the student.
        encoding: 512-dimensional face embedding list.
        
    Returns:
        The ID of the inserted student.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    encoding_json = json.dumps(encoding)
    cursor.execute(
        "INSERT INTO students (name, email, encoding) VALUES (?, ?, ?)",
        (name, email, encoding_json)
    )
    student_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return student_id

def get_all_students() -> List[Dict[str, Any]]:
    """
    Retrieve all registered students with their ID, name, email, and decoded face encoding.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email, encoding FROM students")
    rows = cursor.fetchall()
    conn.close()
    
    students = []
    for row in rows:
        students.append({
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "encoding": json.loads(row["encoding"])
        })
    return students

def get_student_by_id(student_id: int) -> Optional[Dict[str, Any]]:
    """
    Retrieve a student by their ID.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email, encoding FROM students WHERE id = ?", (student_id,))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "encoding": json.loads(row["encoding"])
        }
    return None

def log_attendance(student_id: int, lecture_num: int, date_str: str) -> bool:
    """
    Log attendance for a student for a specific lecture.
    Returns True if logged successfully, False if already logged.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO attendance (student_id, lecture_num, date) VALUES (?, ?, ?)",
            (student_id, lecture_num, date_str)
        )
        conn.commit()
        success = True
    except sqlite3.IntegrityError:
        success = False  # Student already marked present for this lecture
    conn.close()
    return success

def get_student_attendance_records(student_id: int) -> List[Dict[str, Any]]:
    """
    Get all attendance logs for a specific student.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, lecture_num, date FROM attendance WHERE student_id = ? ORDER BY lecture_num ASC",
        (student_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [{"id": r["id"], "lecture_num": r["lecture_num"], "date": r["date"]} for r in rows]

def get_attendance_summary() -> List[Dict[str, Any]]:
    """
    Get a summary of attendance for all students, including total present classes,
    attendance percentage, and status.
    Total lectures: 38. Required: 80% (31 lectures). Max absences/leaves: 6.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Left join to ensure students with 0 attendance are included
    cursor.execute("""
    SELECT s.id, s.name, s.email, COUNT(a.id) as present_count
    FROM students s
    LEFT JOIN attendance a ON s.id = a.student_id
    GROUP BY s.id
    """)
    rows = cursor.fetchall()
    conn.close()
    
    summary = []
    total_lectures = 38
    for row in rows:
        present = row["present_count"]
        # If student has never attended, present is 0
        percentage = (present / total_lectures) * 100
        # Calculate leaves taken (max leaves allowed = 6, i.e. 32 lectures present)
        # However, if current lecture is less than 38, leaves taken can be measured as
        # (current_lecture_count - present_count). But to keep it simple, we treat
        # absences relative to the 38 total lectures, or we can calculate relative to the
        # maximum lectures held. Let's define leaves relative to 38: leaves = 38 - present.
        leaves = total_lectures - present
        
        # Rule: Only 6 leaves acceptable (meaning >= 32 present).
        # Percentage must be >= 80% (30.4 -> 31 present).
        # Let's flag warning if leaves > 6 (which is equivalent to present < 32, i.e. 38 - 6 = 32).
        status = "Good" if leaves <= 6 else "Short Attendance Warning"
        
        summary.append({
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "present_count": present,
            "percentage": round(percentage, 2),
            "leaves": leaves,
            "status": status
        })
    return summary

def log_violation(student_id: int, violation_type: str, timestamp_str: str, duration: float) -> int:
    """
    Log an exam proctoring violation.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO violations (student_id, violation_type, timestamp, duration) VALUES (?, ?, ?, ?)",
        (student_id, violation_type, timestamp_str, duration)
    )
    conn.commit()
    violation_id = cursor.lastrowid
    conn.close()
    return violation_id

def get_violations_by_student(student_id: int) -> List[Dict[str, Any]]:
    """
    Get all logged proctoring violations for a student.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, violation_type, timestamp, duration FROM violations WHERE student_id = ? ORDER BY timestamp DESC",
        (student_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "violation_type": r["violation_type"],
            "timestamp": r["timestamp"],
            "duration": r["duration"]
        } for r in rows
    ]

def get_recent_violations(limit: int = 15) -> List[Dict[str, Any]]:
    """
    Get recent violations across all students.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT v.id, s.name, s.email, v.violation_type, v.timestamp, v.duration
    FROM violations v
    JOIN students s ON v.student_id = s.id
    ORDER BY v.timestamp DESC
    LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "email": r["email"],
            "violation_type": r["violation_type"],
            "timestamp": r["timestamp"],
            "duration": r["duration"]
        } for r in rows
    ]
