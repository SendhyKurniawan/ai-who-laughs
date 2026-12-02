#!/usr/bin/env python3
"""
Script untuk diagnostik masalah deteksi wajah
"""
import cv2
import numpy as np
from deepface import DeepFace
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

def test_webcam():
    """Test apakah webcam berfungsi dan cek kualitas frame"""
    logging.info("=" * 60)
    logging.info("Testing Webcam")
    logging.info("=" * 60)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logging.error("GAGAL: Webcam tidak bisa dibuka")
        return False
    
    ret, frame = cap.read()
    if not ret:
        logging.error("GAGAL: Tidak bisa membaca frame dari webcam")
        cap.release()
        return False
    
    logging.info(f"SUKSES: Webcam terbuka")
    logging.info(f"Frame size: {frame.shape}")
    logging.info(f"Frame dtype: {frame.dtype}")
    logging.info(f"Frame mean value: {frame.mean():.2f}")
    logging.info(f"Frame brightness (HSV V channel): {cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:,:,2].mean():.2f}")
    
    cap.release()
    return True

def test_detector_backends():
    """Test berbagai detector backend untuk deteksi wajah"""
    logging.info("=" * 60)
    logging.info("Testing Detector Backends")
    logging.info("=" * 60)
    
    backends = ['mediapipe', 'opencv', 'dlib', 'mtcnn', 'ssd', 'retinaface']
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logging.error("Webcam tidak bisa dibuka")
        return
    
    ret, frame = cap.read()
    if not ret:
        logging.error("Tidak bisa membaca frame")
        cap.release()
        return
    
    for backend in backends:
        try:
            logging.info(f"\nTesting backend: {backend}")
            result = DeepFace.extract_faces(frame, detector_backend=backend)
            
            if len(result) == 0:
                logging.warning(f"  Result: Tidak ada wajah terdeteksi")
            else:
                logging.info(f"  Result: {len(result)} wajah terdeteksi")
                for i, face_data in enumerate(result):
                    logging.info(f"    Face {i+1}: confidence = {face_data.get('confidence', 'N/A')}")
        except Exception as e:
            logging.error(f"  Error: {type(e).__name__}: {str(e)}")
    
    cap.release()

def test_face_detection_modes():
    """Test deteksi wajah dengan berbagai mode enforce_detection"""
    logging.info("=" * 60)
    logging.info("Testing Face Detection with enforce_detection modes")
    logging.info("=" * 60)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logging.error("Webcam tidak bisa dibuka")
        return
    
    ret, frame = cap.read()
    if not ret:
        logging.error("Tidak bisa membaca frame")
        cap.release()
        return
    
    # Test 1: enforce_detection=False
    logging.info("\nTest 1: enforce_detection=False (tidak strict)")
    try:
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend='mediapipe'
        )
        logging.info(f"  Result: Berhasil")
        if isinstance(result, list):
            logging.info(f"  Detected {len(result)} face(s)")
        else:
            logging.info(f"  Detected emotion: {result.get('dominant_emotion', 'Unknown')}")
    except Exception as e:
        logging.error(f"  Error: {str(e)}")
    
    # Test 2: Resize frame 2x untuk improve detection
    logging.info("\nTest 2: Resized frame (2x) + enforce_detection=False")
    frame_resized = cv2.resize(frame, None, fx=2, fy=2)
    try:
        result = DeepFace.analyze(
            frame_resized,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend='mediapipe'
        )
        logging.info(f"  Result: Berhasil")
        if isinstance(result, list):
            logging.info(f"  Detected {len(result)} face(s)")
    except Exception as e:
        logging.error(f"  Error: {str(e)}")
    
    # Test 3: Histogram equalization untuk improve contrast
    logging.info("\nTest 3: Histogram equalization + enforce_detection=False")
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    frame_hsv[:,:,2] = cv2.equalizeHist(frame_hsv[:,:,2])
    frame_enhanced = cv2.cvtColor(frame_hsv, cv2.COLOR_HSV2BGR)
    try:
        result = DeepFace.analyze(
            frame_enhanced,
            actions=['emotion'],
            enforce_detection=False,
            detector_backend='mediapipe'
        )
        logging.info(f"  Result: Berhasil")
        if isinstance(result, list):
            logging.info(f"  Detected {len(result)} face(s)")
    except Exception as e:
        logging.error(f"  Error: {str(e)}")
    
    cap.release()

def main():
    logging.info("\n" + "=" * 60)
    logging.info("FACE DETECTION DIAGNOSTIC TOOL")
    logging.info("=" * 60)
    
    # Step 1: Test webcam
    if not test_webcam():
        logging.error("Diagnostik gagal: Webcam tidak berfungsi")
        return
    
    # Step 2: Test berbagai backend
    test_detector_backends()
    
    # Step 3: Test berbagai mode
    test_face_detection_modes()
    
    logging.info("\n" + "=" * 60)
    logging.info("REKOMENDASI:")
    logging.info("=" * 60)
    logging.info("1. Pastikan pencahayaan cukup (tidak terlalu gelap)")
    logging.info("2. Posisikan wajah langsung ke kamera (frontal)")
    logging.info("3. Jarak optimal: 30-100 cm dari kamera")
    logging.info("4. Jika masih tidak terdeteksi, coba backend 'retinaface'")
    logging.info("=" * 60)

if __name__ == "__main__":
    main()
