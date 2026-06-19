import cv2
import numpy as np
import torch
from typing import List, Tuple, Dict, Any, Optional
from facenet_pytorch import MTCNN, InceptionResnetV1

class FaceRecognizer:
    def __init__(self):
        """
        Initialize the device-agnostic face detector (MTCNN) and recognizer (InceptionResnetV1).
        """
        # CUDA Device Handling as per AI Rules
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing FaceRecognizer on device: {self.device}")
        
        # MTCNN for face detection
        self.mtcnn = MTCNN(
            image_size=160, 
            margin=14, 
            keep_all=True, 
            post_process=False,
            device=self.device
        )
        
        # InceptionResnetV1 for extracting 512-dimensional embeddings
        self.encoder = InceptionResnetV1(pretrained='vggface2', device=self.device).eval()

    def get_face_embeddings(self, frame_bgr: np.ndarray) -> List[Tuple[np.ndarray, List[float], np.ndarray]]:
        """
        Detect faces in the frame, generate 512-dimensional embeddings, and return landmarks.
        
        Args:
            frame_bgr: The input image array in BGR format (OpenCV standard).
            
        Returns:
            A list of tuples: (bounding_box_coords, embedding_list, landmarks_5).
            bounding_box_coords: Array of [x1, y1, x2, y2].
            embedding_list: 512 float values representing the face.
            landmarks_5: Array of [5, 2] landmarks (eyes, nose, mouth corners).
        """
        # Convert BGR (OpenCV default) to RGB (PyTorch/PIL default) as per Color Space Consistency rule
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        # Detect faces with landmarks
        boxes, _, landmarks = self.mtcnn.detect(frame_rgb, landmarks=True)
        
        if boxes is None or len(boxes) == 0:
            return []
            
        results = []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(val) for val in box]
            # Boundary checks
            h, w, _ = frame_rgb.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
                
            face_img = frame_rgb[y1:y2, x1:x2]
            if face_img.size == 0:
                continue
                
            # Resize to expected 160x160 for InceptionResnetV1
            face_resized = cv2.resize(face_img, (160, 160))
            
            # Normalize to [-1, 1] range as expected by InceptionResnetV1
            face_normalized = (face_resized.astype(np.float32) - 127.5) / 128.0
            
            # Convert to PyTorch tensor [C, H, W]
            face_tensor = torch.tensor(face_normalized).permute(2, 0, 1).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # Extract embeddings
                embedding_tensor = self.encoder(face_tensor)
                # InceptionResnetV1 outputs unit-normalized embeddings
                embedding_np = embedding_tensor.squeeze().cpu().numpy()
                
            # landmarks[i] is the [5, 2] array of landmarks for this face
            face_landmarks = landmarks[i] if landmarks is not None else np.zeros((5, 2))
                
            results.append((np.array([x1, y1, x2, y2]), embedding_np.tolist(), face_landmarks))
            
        return results

    def match_face(
        self, 
        embedding: List[float], 
        registered_students: List[Dict[str, Any]], 
        threshold: float = 0.55
    ) -> Tuple[Optional[int], Optional[str], float]:
        """
        Compare a face embedding against registered student embeddings using Cosine Similarity.
        
        Args:
            embedding: The 512-dim embedding to match.
            registered_students: List of student dictionaries with keys "id", "name", "encoding".
            threshold: Cosine similarity threshold for a match.
            
        Returns:
            Tuple of (student_id, student_name, similarity_score).
            If no match is found, returns (None, "Unknown", highest_similarity).
        """
        if not registered_students:
            return None, "Unknown", 0.0
            
        emb1 = np.array(embedding)
        # Normalize just in case
        emb1 = emb1 / np.linalg.norm(emb1)
        
        best_student_id = None
        best_student_name = "Unknown"
        best_score = -1.0
        
        for student in registered_students:
            emb2 = np.array(student["encoding"])
            emb2 = emb2 / np.linalg.norm(emb2)
            
            # Cosine similarity is dot product for unit-normalized vectors
            similarity = float(np.dot(emb1, emb2))
            
            if similarity > best_score:
                best_score = similarity
                if similarity >= threshold:
                    best_student_id = student["id"]
                    best_student_name = student["name"]
                    
        return best_student_id, best_student_name, best_score
