import cv2
import threading
import time
from typing import Optional, Tuple

class WebcamVideoStream:
    def __init__(self, src: int = 0):
        """
        Initialize the webcam stream and start the thread to read frames.
        
        Args:
            src: Index of the camera device (default 0).
        """
        self.stream = cv2.VideoCapture(src)
        # Check if camera opened successfully
        self.grabbed, self.frame = self.stream.read()
        self.started = False
        self.read_lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

    def start(self) -> 'WebcamVideoStream':
        """
        Start the background frame reading thread.
        """
        if self.started:
            return self
        self.started = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def update(self) -> None:
        """
        Continuously read frames from the camera until stopped.
        """
        while self.started:
            grabbed, frame = self.stream.read()
            if grabbed:
                with self.read_lock:
                    self.grabbed = grabbed
                    self.frame = frame
            # Yield CPU execution briefly
            time.sleep(0.01)

    def read(self) -> Tuple[bool, Optional[cv2.Mat]]:
        """
        Thread-safe read of the latest frame.
        """
        with self.read_lock:
            grabbed = self.grabbed
            frame = self.frame.copy() if self.frame is not None else None
        return grabbed, frame

    def stop(self) -> None:
        """
        Stop the thread and release camera resources.
        """
        self.started = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.stream.release()
