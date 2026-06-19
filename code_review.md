# Code Review: ClassEye Core Architecture

This document contains the engineering review of the **ClassEye** system before merging the `feature/cv-fundamentals-lab` branch into `main`.

---

## 1. Architectural Highlights
The system follows a modular, decoupled architecture which separates processing logic from presentation and persistence:
* **`database.py`**: Controls SQLite schema and transaction helpers. Employs raw queries wrapped in clean type-hinted helper functions. Check constraints ensure lecture bounds (`1 <= lecture_num <= 38`).
* **`attendance.py`**: Encapsulates Deep Learning face detection and embeddings using `facenet-pytorch`. Unit L2-normalized vectors are matched via a vectorized dot product representing Cosine Similarity.
* **`invigilator.py`**: Solves 3D head pose using MediaPipe Face Mesh and OpenCV `solvePnP`. This separates geometric calculations from UI loops.
* **`inference.py`**: Implements a dedicated background thread for frame acquisition, decoupling camera latency from UI frame-rates.
* **`app.py`**: Serves as the interactive boundary, coordinating database states and webcam feeds into a reactive Streamlit UI.

---

## 2. Performance & Thread Optimization

### 🚀 Face Recognition Throttle (Frame-Skipping)
Running face detection and high-dimensional ResNet encoding on every frame is computationally expensive. 
* **Design Decision**: The face recognition pipeline is throttled to run **every 8 frames** in the UI loop.
* **Result**: During intermediate frames, the UI renders the bounding box coordinates computed from the last recognition step, dropping face recognition CPU/GPU utilization by **~87%** while maintaining smooth visual updates.

### 🧵 Thread-Safe Video Frame Grabber
Streamlit runs in a stateless, iterative execution model. Running standard blocking `cv2.VideoCapture().read()` in the main thread leads to UI stuttering and accumulated lag.
* **Design Decision**: The `WebcamVideoStream` class initializes a background daemon thread that updates the frame buffer at maximum camera capability.
* **Result**: Reading a frame is non-blocking and instant (using a thread lock for safety). If Streamlit runs slower than the webcam, frames are skipped automatically, ensuring the dashboard displays only the *latest* frame.

---

## 3. Deep Learning & GPU Memory Management

### 💻 Device-Agnostic Setup
In compliance with the CUDA handling guidelines:
```python
self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```
* The neural networks (`MTCNN` and `InceptionResnetV1`) are loaded to `self.device`.
* If a CUDA-enabled GPU (with matching PyTorch libraries) is detected, the models run on hardware acceleration. Otherwise, they fallback seamlessly to CPU.

### 🧠 Inference Optimizations
* The feature encoder is explicitly set to evaluation mode (`.eval()`), disabling dropout/batch-norm tracking.
* The tensor calculations are wrapped in a `with torch.no_grad():` block to disable gradient tracking, saving significant VRAM and compute cycles:
```python
with torch.no_grad():
    embedding_tensor = self.encoder(face_tensor)
```

---

## 4. Recommendations for Production Deployment
1. **Model Compiler**: Compile the PyTorch models using `torch.compile(self.encoder)` when migrating to PyTorch 2.0+ for faster inference times.
2. **ONNX Export**: For deployment on low-power edge platforms, export `InceptionResnetV1` to ONNX format and run using `onnxruntime` with DirectML or OpenVINO.
3. **Database Indexing**: Add an index on `attendance(student_id)` and `violations(student_id)` as the database scales to speed up statistics queries.
