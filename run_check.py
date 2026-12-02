#!/usr/bin/env python3
"""
Script untuk mengecek dependency dan menjalankan emotion detection app
"""
import subprocess
import sys
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

def check_dependencies():
    """Check pip dependencies"""
    logging.info("Checking pip dependencies...")
    result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    
    if result.returncode == 0:
        logging.info("All dependencies OK: No conflicts detected")
        return True
    else:
        logging.error("Dependency conflicts found:")
        logging.error(result.stdout)
        return False

def main():
    logging.info("=" * 60)
    logging.info("Emotion Detection Setup Check")
    logging.info("=" * 60)
    
    if check_dependencies():
        logging.info("Dependencies verified. Ready to run app.")
        logging.info("Starting emotion_gui_deepface.py...")
        subprocess.run([sys.executable, "emotion_gui_deepface.py"])
    else:
        logging.error("Please fix dependency conflicts before running")
        sys.exit(1)

if __name__ == "__main__":
    main()
