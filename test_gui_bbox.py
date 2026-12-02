#!/usr/bin/env python3
"""
Script untuk test dan debug bounding box issue di GUI
Mencoba simulasi alur yang sama seperti emotion_gui_deepface.py
"""
import threading
import time
import queue
import cv2
from deepface import DeepFace
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
import logging

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s: %(message)s', datefmt='%H:%M:%S')

ANALYZE_INTERVAL = 1.0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

class TestEmotionAnalyzer(threading.Thread):
    def __init__(self, frame_queue, result_queue, interval=1.0):
        super().__init__(daemon=True)
        self.frame_queue = frame_queue
        self.result_queue = result_queue
        self.interval = interval
        self._stop = threading.Event()

    def run(self):
        logging.info("Analyzer thread started")
        last_time = 0
        while not self._stop.is_set():
            try:
                frame = None
                while True:
                    frame = self.frame_queue.get_nowait()
            except queue.Empty:
                frame = None

            if frame is not None and (time.time() - last_time) >= self.interval:
                last_time = time.time()
                try:
                    logging.debug(f"Analyzing frame (size: {frame.shape})")
                    
                    # Extract faces
                    faces = DeepFace.extract_faces(frame, detector_backend='mediapipe')
                    logging.info(f"Extracted {len(faces)} face(s)")
                    
                    if len(faces) == 0:
                        logging.warning("No faces detected")
                        self.result_queue.put({'error': 'No face', 'faces': []})
                        continue
                    
                    # Analyze
                    result = DeepFace.analyze(
                        frame,
                        actions=['emotion'],
                        enforce_detection=False,
                        detector_backend='mediapipe'
                    )
                    
                    if isinstance(result, list):
                        if len(result) == 0:
                            logging.warning("No faces in analysis")
                            self.result_queue.put({'error': 'No face', 'faces': []})
                            continue
                        result = result[0]
                    
                    result['faces'] = faces
                    logging.info(f"Analysis complete. Putting result with {len(faces)} faces")
                    self.result_queue.put(result)
                    
                except Exception as e:
                    logging.exception(f"Analysis error: {e}")
                    self.result_queue.put({'error': str(e), 'faces': []})
            time.sleep(0.01)

    def stop(self):
        self._stop.set()


class TestGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Debug Bounding Box")
        self.root.geometry("800x600")
        logging.info("GUI initialized")
        
        # Canvas untuk frame
        self.canvas = tk.Label(root, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Status label
        self.status_label = tk.Label(root, text="Status: Starting", bg="yellow")
        self.status_label.pack(fill=tk.X)
        
        # Face boxes storage
        self.face_boxes = []
        
        # Setup webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            logging.error("Cannot open webcam")
            self.status_label.config(text="ERROR: Cannot open webcam", bg="red")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        # Queues
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)
        
        # Analyzer
        self.analyzer = TestEmotionAnalyzer(self.frame_queue, self.result_queue, interval=ANALYZE_INTERVAL)
        self.analyzer.start()
        logging.info("Analyzer started")
        
        self.running = True
        self.last_result_time = 0
        self.update_loop()

    def draw_faces(self, frame, faces):
        """Draw faces on frame"""
        if not faces:
            return frame
        
        frame_copy = frame.copy()
        logging.debug(f"Drawing {len(faces)} faces")
        
        for i, face_data in enumerate(faces):
            facial_area = face_data.get('facial_area', {})
            x = int(facial_area.get('x', 0))
            y = int(facial_area.get('y', 0))
            w = int(facial_area.get('w', 0))
            h = int(facial_area.get('h', 0))
            
            logging.debug(f"Face {i}: ({x},{y}) {w}x{h}")
            
            # Draw rect
            cv2.rectangle(frame_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
            conf = face_data.get('confidence', 0)
            cv2.putText(frame_copy, f"Face {conf:.2f}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame_copy

    def update_loop(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.status_label.config(text="ERROR: Cannot read frame", bg="red")
            self.root.after(100, self.update_loop)
            return

        # Flip
        frame = cv2.flip(frame, 1)

        # Queue frame
        try:
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put_nowait(frame.copy())
            logging.debug("Frame queued")
        except queue.Full:
            logging.warning("Frame queue full")

        # Check results
        try:
            result = self.result_queue.get_nowait()
            if result:
                self.face_boxes = result.get('faces', [])
                logging.info(f"Got result with {len(self.face_boxes)} faces")
                
                if 'error' in result:
                    self.status_label.config(text=f"Error: {result['error']}", bg="orange")
                else:
                    emotion = result.get('dominant_emotion', 'Unknown')
                    self.status_label.config(text=f"Detected: {emotion} | Faces: {len(self.face_boxes)}", bg="green")
                
                self.last_result_time = time.time()
        except queue.Empty:
            logging.debug("No result yet")
            if time.time() - self.last_result_time > 3:
                self.status_label.config(text="Status: Waiting for detection", bg="yellow")
                self.face_boxes = []

        # Display
        display_frame = frame.copy()
        if self.face_boxes:
            logging.debug(f"Drawing {len(self.face_boxes)} boxes")
            display_frame = self.draw_faces(display_frame, self.face_boxes)
        
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img_pil)
        
        self.canvas.imgtk = imgtk
        self.canvas.config(image=imgtk)

        self.root.after(10, self.update_loop)

    def on_close(self):
        self.running = False
        self.analyzer.stop()
        try:
            self.cap.release()
        except:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    root.protocol("WM_DELETE_WINDOW", lambda: gui.on_close() if 'gui' in locals() else root.destroy())
    gui = TestGUI(root)
    root.mainloop()
