# ClassEye: AI Attendance & Smart Invigilator System

ClassEye is an intelligent classroom management and exam proctoring solution built for the CS-4059 (Fundamentals of Computer Vision) syllabus. It utilizes state-of-the-art computer vision models and real-time facial analysis to solve two critical classroom tasks: automated student attendance marking and automated exam invigilation.

---

## Key Features

### 1. Smart Face Attendance System
* **Automated Scanner**: Scans frames from a webcam, detects faces using **MTCNN**, and extracts robust 512-dimensional face embeddings using a pre-trained **InceptionResnetV1 (FaceNet)** model.
* **Database Matching**: Matches embeddings against registered student profiles in a local **SQLite** database using Cosine Similarity.
* **Attendance Ledger**: Logs attendance for specific lectures (1 to 38). Calculates present count, leave counts, and attendance percentage.
* **80% Rule & Short Notice Engine**: If a student's leaves exceed 6 (which drops attendance below 80%), they are marked with a Red warning badge on the dashboard. Audits can trigger simulated warning emails logged locally in `data/email_sent_log.json`.

### 2. Smart AI Invigilator (Proctoring)
* **Landmark Tracking**: Employs **MediaPipe Face Mesh** to extract 468 3D landmarks in real-time.
* **Head Pose Estimation**: Feeds 6 key landmarks (nose tip, chin, eye outer corners, mouth corners) into OpenCV's Iterative `solvePnP` solver to estimate 3D rotation vectors.
* **Euler Angle Conversion**: Converts rotation matrices to Yaw, Pitch, and Roll degrees.
* **Suspicious Activity Alert**:
  * **Green Zone**: Focused on paper (looking straight or down at the desk).
  * **Yellow Zone**: Brief deviation (looking up or to the sides for < 1.5 seconds).
  * **Red Zone**: Looking away from paper (e.g., looking left/right at other screens, or up/around) for $\ge$ 1.5 seconds. Highlights the camera frame in Red, sounds a warning toast, and registers a cheating violation in the database, sending an automated email warning.
  * **Student Missing Alert**: Triggers Red Zone status if the student leaves their seat (no face detected for $\ge$ 2.0 seconds).

---

## Repository Structure

```
├── .clinerules            # AI coding instructions (copied from Ai rules.txt)
├── .cursorrules           # AI coding instructions (copied from Ai rules.txt)
├── .gitignore             # Git ignore configuration
├── requirements.txt       # Python library dependencies
├── README.md              # Project documentation
├── data/
│   ├── database.db        # SQLite database storing student and log tables
│   ├── faces/             # Saved photos of registered students (git-ignored)
│   └── email_sent_log.json# Logs of sent notifications (simulated SMTP)
├── src/
│   ├── database.py        # Database schema initialization and CRUD queries
│   ├── attendance.py      # MTCNN & FaceNet recognizer module
│   ├── invigilator.py     # MediaPipe pose solver and proctoring logic
│   ├── email_service.py   # Automated warning email logger
│   ├── inference.py       # Threaded webcam frame grabber
│   └── app.py             # Streamlit dashboard user interface
├── tests/
    └── test_logic.py      # Unit test suite verifying thresholds and math
```

---

## Installation & Setup

Ensure you have Python 3.10+ installed on your system.

### 1. Initialize Virtual Environment
Initialize a clean local python environment to prevent global package pollutions:
```bash
python -m venv .venv
```

### 2. Activate Environment
* **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
* **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies
```bash
.venv\Scripts\pip install -r requirements.txt
```

---

## Running the Application

### 1. Start the Streamlit Dashboard
```bash
.venv\Scripts\streamlit run src/app.py
```
This launches a browser page at `http://localhost:8501`.

### 2. Modes in the Application:
* **Dashboard & Records**: Displays attendance tables, proctoring violation logs, and history of simulated outbound email warnings. Run an "Attendance Audit" to flag students under 80% attendance.
* **Smart Face Attendance**: Turn on the webcam and scan faces. Recognized students are instantly marked present for the selected lecture.
* **Smart Invigilator Proctoring**: Select a student candidate and turn on the camera. Move your head around (yaw/pitch) to test the Green/Yellow/Red proctoring states. Uses a **Demo Simulator** fallback if no webcam is available.
* **Register New Student**: Type a name and email, and take a quick snapshot to enroll their face encoding.

---

## Running Unit Tests
Validate mathematics and state machines using `unittest` and `pytest`:
```bash
.venv\Scripts\pytest tests/
```
