#!/usr/bin/env python3
"""
Script untuk test bounding box visualization dan kamera secara detail
"""
import cv2
import numpy as np
from deepface import DeepFace
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

def test_bounding_box_drawing():
    """Test menggambar bounding box di frame"""
    logging.info("=" * 60)
    logging.info("Testing Bounding Box Drawing")
    logging.info("=" * 60)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logging.error("GAGAL: Webcam tidak bisa dibuka")
        return False
    
    ret, frame = cap.read()
    if not ret:
        logging.error("GAGAL: Tidak bisa membaca frame")
        cap.release()
        return False
    
    logging.info(f"Frame loaded: {frame.shape}")
    
    # Test extract faces
    logging.info("Extracting faces...")
    try:
        faces = DeepFace.extract_faces(frame, detector_backend='mediapipe')
        logging.info(f"Faces extracted: {len(faces)}")
        
        if len(faces) == 0:
            logging.warning("Tidak ada wajah terdeteksi")
            cap.release()
            return False
        
        # Print face data
        for i, face_data in enumerate(faces):
            logging.info(f"\nFace {i+1}:")
            logging.info(f"  Keys: {face_data.keys()}")
            logging.info(f"  Facial area: {face_data.get('facial_area', 'N/A')}")
            logging.info(f"  Confidence: {face_data.get('confidence', 'N/A')}")
            
            # Extract coordinates
            facial_area = face_data.get('facial_area', {})
            x = facial_area.get('x', 0)
            y = facial_area.get('y', 0)
            w = facial_area.get('w', 0)
            h = facial_area.get('h', 0)
            
            logging.info(f"  Coordinates: x={x}, y={y}, w={w}, h={h}")
            
            # Try to draw
            frame_copy = frame.copy()
            cv2.rectangle(frame_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame_copy, f"Face {face_data.get('confidence', 0):.2f}", 
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            logging.info(f"  Rectangle drawn successfully")
            
            # Save the frame
            output_file = f"d:\\Projects\\aiwholaughs\\face_box_test_{i}.jpg"
            cv2.imwrite(output_file, frame_copy)
            logging.info(f"  Saved to: {output_file}")
        
        cap.release()
        return True
        
    except Exception as e:
        logging.error(f"Error: {type(e).__name__}: {str(e)}")
        cap.release()
        return False

def test_webcam_properties():
    """Test detail properties webcam"""
    logging.info("=" * 60)
    logging.info("Testing Webcam Properties")
    logging.info("=" * 60)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logging.error("GAGAL: Webcam tidak bisa dibuka")
        return False
    
    # Get properties
    props = {
        'FRAME_WIDTH': cv2.CAP_PROP_FRAME_WIDTH,
        'FRAME_HEIGHT': cv2.CAP_PROP_FRAME_HEIGHT,
        'FPS': cv2.CAP_PROP_FPS,
        'BRIGHTNESS': cv2.CAP_PROP_BRIGHTNESS,
        'CONTRAST': cv2.CAP_PROP_CONTRAST,
        'SATURATION': cv2.CAP_PROP_SATURATION,
        'HUE': cv2.CAP_PROP_HUE,
        'GAIN': cv2.CAP_PROP_GAIN,
        'EXPOSURE': cv2.CAP_PROP_EXPOSURE,
    }
    
    logging.info("Webcam Properties:")
    for prop_name, prop_id in props.items():
        try:
            value = cap.get(prop_id)
            logging.info(f"  {prop_name}: {value}")
        except Exception as e:
            logging.warning(f"  {prop_name}: Error - {e}")
    
    cap.release()
    return True

def test_frame_multiple_times():
    """Test reading multiple frames"""
    logging.info("=" * 60)
    logging.info("Testing Multiple Frame Reads")
    logging.info("=" * 60)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logging.error("GAGAL: Webcam tidak bisa dibuka")
        return False
    
    for i in range(5):
        ret, frame = cap.read()
        if ret:
            logging.info(f"Frame {i}: OK - {frame.shape}, mean={frame.mean():.2f}")
        else:
            logging.error(f"Frame {i}: FAILED")
    
    cap.release()
    return True

def main():
    logging.info("\n" + "=" * 60)
    logging.info("WEBCAM & BOUNDING BOX DETAIL TEST")
    logging.info("=" * 60)
    
    # Test 1: Webcam properties
    test_webcam_properties()
    
    # Test 2: Multiple frames
    test_frame_multiple_times()
    
    # Test 3: Bounding box drawing
    test_bounding_box_drawing()
    
    logging.info("\n" + "=" * 60)
    logging.info("TEST SELESAI")
    logging.info("=" * 60)
    logging.info("Jika bounding box test berhasil:")
    logging.info("  - Cek file face_box_test_*.jpg di direktori aiwholaughs")
    logging.info("  - File tersebut akan menunjukkan bounding box yang digambar")
    logging.info("=" * 60)

if __name__ == "__main__":
    main()
