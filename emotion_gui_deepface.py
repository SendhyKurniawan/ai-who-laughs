import threading
import time
import queue
import cv2
from deepface import DeepFace
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
import logging

# --- Konfigurasi ---
FACE_DETECT_INTERVAL = 0.1   # detik antara face detection (cepat, setiap frame untuk realtime)
EMOTION_ANALYZE_INTERVAL = 2.0  # detik antara analisis emosi (lambat, jarang agar realtime)
WEBCAM_INDEX = 0        # ubah jika menggunakan kamera lain
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
VERBOSE_LOGGING = False  # set True untuk logging per-frame (debug)
MIN_FACE_CONFIDENCE = 0.5  # confidence minimal untuk wajah (0-1), naikkan untuk strict detection
MIN_FACE_SIZE = 20  # ukuran minimal wajah dalam pixel (width & height)

# logging config
LOG_LEVEL = logging.DEBUG if VERBOSE_LOGGING else logging.INFO
logging.basicConfig(level=LOG_LEVEL, format='%(asctime)s %(levelname)s: %(message)s', datefmt='%H:%M:%S')

# --- Fungsi untuk memverifikasi model loading ---
def verify_model_loading():
    """Cek apakah DeepFace model dapat di-load dengan sukses."""
    logging.info("Verifying DeepFace model loading...")
    try:
        # Coba analyze dengan dummy frame kecil untuk load model
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        logging.debug("Calling DeepFace.analyze to preload models...")
        result = DeepFace.analyze(
            dummy_frame,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend='mediapipe'
        )
        logging.info("DeepFace models loaded successfully")
        return True
    except Exception as e:
        logging.error(f"FATAL: DeepFace model loading failed: {str(e)}")
        logging.error("Pastikan dependency terinstall: pip install deepface tensorflow opencv-python")
        return False

# --- Worker untuk melakukan analisis (agar GUI tetap responsif) ---
class EmotionAnalyzer(threading.Thread):
    def __init__(self, frame_queue, result_queue, face_interval=0.1, emotion_interval=2.0):
        super().__init__(daemon=True)
        self.frame_queue = frame_queue
        self.result_queue = result_queue
        self.face_interval = face_interval  # untuk face detection
        self.emotion_interval = emotion_interval  # untuk emotion analysis
        self._stop = threading.Event()
        self.consecutive_errors = 0
        self.max_consecutive_errors = 10
        logging.info(f"EmotionAnalyzer initialized (face_interval={self.face_interval}s, emotion_interval={self.emotion_interval}s)")

    def run(self):
        logging.info("EmotionAnalyzer thread started")
        last_face_time = 0
        last_emotion_time = 0
        current_frame = None
        
        while not self._stop.is_set():
            try:
                # ambil frame paling baru (non-blocking)
                try:
                    current_frame = self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            except Exception as e:
                logging.debug(f"Error getting frame: {e}")

            current_time = time.time()
            
            # === FACE DETECTION (SETIAP 0.1 detik - CEPAT) ===
            if current_frame is not None and (current_time - last_face_time) >= self.face_interval:
                last_face_time = current_time
                try:
                    faces = DeepFace.extract_faces(current_frame, detector_backend='mediapipe', enforce_detection=False)
                    # Filter faces based on confidence dan ukuran
                    valid_faces = []
                    for face in faces:
                        confidence = face.get('confidence', 0)
                        facial_area = face.get('facial_area', {})
                        w = facial_area.get('w', 0)
                        h = facial_area.get('h', 0)
                        
                        # Check confidence dan ukuran minimal
                        if confidence >= MIN_FACE_CONFIDENCE and w >= MIN_FACE_SIZE and h >= MIN_FACE_SIZE:
                            valid_faces.append(face)
                            logging.debug(f"Valid face detected: confidence={confidence:.3f}, size={w}x{h}")
                        else:
                            logging.debug(f"Face filtered out: confidence={confidence:.3f}, size={w}x{h}")
                    
                    if len(valid_faces) > 0:
                        logging.debug(f"Detected {len(valid_faces)} valid face(s)")
                        # Kirim result dengan faces (untuk bounding box)
                        self.result_queue.put({'faces': valid_faces, 'type': 'face_detection'})
                except Exception as e:
                    logging.debug(f"Face detection error: {e}")
            
            # === EMOTION ANALYSIS (SETIAP 2 detik - LAMBAT) ===
            if current_frame is not None and (current_time - last_emotion_time) >= self.emotion_interval:
                last_emotion_time = current_time
                try:
                    result = DeepFace.analyze(
                        current_frame,
                        actions=['emotion', 'age', 'gender', 'race'],
                        enforce_detection=False,  # Kembali ke False untuk flexibility
                        detector_backend='mediapipe'
                    )
                    
                    # result bisa berupa dict atau list
                    if isinstance(result, list):
                        if len(result) == 0:
                            logging.warning("No face detected in emotion analysis")
                            continue
                        result = result[0]
                    
                    # Hitung confidence dari emotion probability (bukan score field)
                    dominant_emotion = result.get('dominant_emotion', 'unknown')
                    emotions = result.get('emotion', {})
                    
                    # Confidence = probability dari dominant emotion dibagi 100
                    confidence = emotions.get(dominant_emotion, 0) / 100.0 if emotions else 0
                    
                    # Only skip jika wajah tidak terdeteksi atau confidence 0
                    if confidence <= 0:
                        logging.debug(f"Skipped: No valid emotion confidence")
                        continue
                    
                    result['type'] = 'emotion_analysis'
                    result['_calculated_confidence'] = confidence  # Store untuk GUI
                    logging.info(f"Emotion analysis completed: {dominant_emotion} (confidence: {confidence:.3f})")
                    self.result_queue.put(result)
                    self.consecutive_errors = 0
                    
                except Exception as e:
                    logging.warning(f"Emotion analysis error: {type(e).__name__}: {str(e)}")
                    self.consecutive_errors += 1
                    if self.consecutive_errors > self.max_consecutive_errors:
                        logging.error(f"Too many consecutive errors ({self.consecutive_errors})")
            
            time.sleep(0.01)

    def stop(self):
        logging.info("Stopping EmotionAnalyzer thread")
        self._stop.set()

# --- GUI utama ---
class EmotionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Deteksi Emosi")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        logging.info("Starting EmotionApp GUI")
        
        # Track untuk status dan waktu
        self.last_detection_time = 0
        self.detection_timeout = 3.0  # update status setelah 3 detik tanpa deteksi
        self.face_boxes = []  # Store face bounding boxes for drawing

        # Canvas untuk menampilkan frame
        self.canvas = tk.Label(root)
        self.canvas.pack()

        # Label info emosi
        self.info_frame = tk.Frame(root)
        self.info_frame.pack(fill=tk.X)
        self.emotion_label = tk.Label(self.info_frame, text="Emosi: -", font=("Helvetica", 16))
        self.emotion_label.pack(side=tk.LEFT, padx=10)
        self.conf_label = tk.Label(self.info_frame, text="Confidence: -", font=("Helvetica", 12))
        self.conf_label.pack(side=tk.LEFT, padx=10)
        self.status_label = tk.Label(self.info_frame, text="Status: Idle", font=("Helvetica", 10))
        self.status_label.pack(side=tk.RIGHT, padx=10)

        # Label info demographics (Age, Gender, Race)
        self.demo_frame = tk.Frame(root)
        self.demo_frame.pack(fill=tk.X)
        self.age_label = tk.Label(self.demo_frame, text="Age: -", font=("Helvetica", 11))
        self.age_label.pack(side=tk.LEFT, padx=10)
        self.gender_label = tk.Label(self.demo_frame, text="Gender: -", font=("Helvetica", 11))
        self.gender_label.pack(side=tk.LEFT, padx=10)
        self.race_label = tk.Label(self.demo_frame, text="Race: -", font=("Helvetica", 11))
        self.race_label.pack(side=tk.LEFT, padx=10)

        # Probabilitas emosi (multi-line)
        self.probs_text = tk.Text(root, height=7, width=40)
        self.probs_text.pack(padx=10, pady=6)
        self.probs_text.configure(state='disabled')

        # Setup webcam
        self.cap = cv2.VideoCapture(WEBCAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if not self.cap.isOpened():
            logging.error(f"Webcam index {WEBCAM_INDEX} tidak bisa dibuka")
        else:
            logging.info(f"Webcam index {WEBCAM_INDEX} terbuka (resolution {FRAME_WIDTH}x{FRAME_HEIGHT})")

        # Queues dan worker
        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=5)  # larger queue untuk handle face+emotion results
        self.analyzer = EmotionAnalyzer(self.frame_queue, self.result_queue, 
                                        face_interval=FACE_DETECT_INTERVAL, 
                                        emotion_interval=EMOTION_ANALYZE_INTERVAL)
        self.analyzer.start()
        logging.info("EmotionAnalyzer worker started")

        self.running = True
        self.update_loop()

    def draw_face_boxes(self, frame, faces):
        """Draw bounding boxes untuk detected faces"""
        if not faces or len(faces) == 0:
            return frame
        
        frame_copy = frame.copy()
        for face_data in faces:
            try:
                facial_area = face_data.get('facial_area', {})
                x = facial_area.get('x', 0)
                y = facial_area.get('y', 0)
                w = facial_area.get('w', 0)
                h = facial_area.get('h', 0)
                
                # Ensure coordinates are integers
                x, y, w, h = int(x), int(y), int(w), int(h)
                
                # Draw rectangle with green color
                cv2.rectangle(frame_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Draw confidence text
                confidence = face_data.get('confidence', 0)
                text = f"Face {confidence:.2f}"
                cv2.putText(frame_copy, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                logging.debug(f"Drew face box: ({x},{y}) {w}x{h}, confidence: {confidence}")
            except Exception as e:
                logging.error(f"Error drawing face box: {e}")
        
        return frame_copy

    def update_loop(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.status_label.config(text="Status: Tidak dapat membaca kamera")
            logging.error("Gagal membaca frame dari kamera")
            self.root.after(100, self.update_loop)
            return

        # Flip horizontally agar mirip selfie
        frame = cv2.flip(frame, 1)

        # Send a copy ke analyzer (BGR image)
        try:
            # pastikan queue tidak penuh
            if self.frame_queue.full():
                # kosongkan satu agar ter-update ke frame terbaru
                try:
                    _ = self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put_nowait(frame.copy())
            logging.debug(f"Frame queued (RGB mean: {frame.mean():.1f})") 
        except queue.Full:
            logging.warning("Frame queue penuh: satu frame terlewat")

        # Ubah BGR->RGB lalu convert ke PIL untuk Tkinter
        display_frame = frame.copy()
        
        # Draw face boxes jika ada
        if self.face_boxes and len(self.face_boxes) > 0:
            logging.debug(f"Drawing {len(self.face_boxes)} face box(es)")
            display_frame = self.draw_face_boxes(display_frame, self.face_boxes)
        
        # Convert to RGB for display
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img_pil)
        self.canvas.imgtk = imgtk  # reference supaya tidak di-GC
        self.canvas.config(image=imgtk)

        # Cek hasil analisis terbaru
        result_processed = False
        try:
            while not result_processed:  # Process semua result yang tersedia
                result = self.result_queue.get_nowait()
                if result is None:
                    break
                
                result_type = result.get('type', 'emotion_analysis')
                
                if result_type == 'face_detection':
                    # Update bounding boxes immediately (fast path)
                    faces = result.get('faces', [])
                    self.face_boxes = faces
                    if len(faces) > 0:
                        logging.debug(f"Face detection: {len(faces)} face(s) detected")
                        self.status_label.config(text=f"Status: {len(faces)} wajah terdeteksi")
                        self.last_detection_time = time.time()
                    else:
                        if time.time() - self.last_detection_time > self.detection_timeout:
                            self.status_label.config(text="Status: Menunggu deteksi wajah...")
                            self.face_boxes = []
                
                elif result_type == 'emotion_analysis':
                    # Update emotion analysis (can be slow)
                    if 'error' in result:
                        logging.error(f"Emotion analysis error: {result['error']}")
                        self.status_label.config(text=f"Status: Error - {result['error']}")
                    else:
                        dominant = result.get('dominant_emotion', '-')
                        emotions = result.get('emotion', {})
                        
                        # Format emotion probabilities
                        probs_lines = []
                        for k, v in emotions.items():
                            probs_lines.append(f"{k.capitalize():10s}: {v:.2f}%")
                        probs_text = "\n".join(probs_lines)
                        
                        # Get confidence dari analyzer (sudah dihitung dengan benar)
                        conf = result.get('_calculated_confidence', 0)
                        conf_str = f"{conf:.3f}"
                        
                        # Get Age, Gender, Race
                        age = result.get('age', '-')
                        gender = result.get('dominant_gender', '-')
                        race = result.get('dominant_race', '-')
                        
                        # Handle age format (sometimes it's a string, sometimes a number)
                        if age != '-':
                            try:
                                age = int(float(age)) if isinstance(age, (int, float, str)) else age
                            except:
                                pass
                        
                        # Update labels
                        self.emotion_label.config(text=f"Emosi: {dominant}")
                        self.conf_label.config(text=f"Confidence: {conf_str}")
                        self.age_label.config(text=f"Age: {age}")
                        self.gender_label.config(text=f"Gender: {gender}")
                        self.race_label.config(text=f"Race: {race}")
                        
                        logging.info(f"Emotion detected: {dominant} (confidence: {conf_str}) | Age: {age}, Gender: {gender}, Race: {race}")
                        self.probs_text.configure(state='normal')
                        self.probs_text.delete('1.0', tk.END)
                        self.probs_text.insert(tk.END, probs_text)
                        self.probs_text.configure(state='disabled')
                
                result_processed = True
                
        except queue.Empty:
            pass

        self.root.after(10, self.update_loop)

    def on_close(self):
        self.running = False
        self.analyzer.stop()
        try:
            self.cap.release()
        except:
            pass
        logging.info("Closing EmotionApp and releasing resources")
        try:
            self.root.destroy()
        except Exception:
            logging.exception("Error while destroying GUI root")

if __name__ == "__main__":
    # pengecekan import minimal
    try:
        logging.info("=" * 60)
        logging.info("Starting Emotion Detection Application")
        logging.info("=" * 60)
        
        # Verifikasi model loading sebelum membuka GUI
        if not verify_model_loading():
            logging.critical("Application startup aborted: Model loading failed")
            exit(1)
        
        logging.info("All models loaded. Starting GUI...")
        root = tk.Tk()
        app = EmotionApp(root)
        root.mainloop()
    except Exception as e:
        logging.exception("Terjadi error saat menjalankan aplikasi")
        logging.error("Pastikan dependency sudah terinstall: deepface, opencv-python, pillow, tensorflow")
