# AI Who Laughs

Desktop tools for real-time facial emotion detection from a webcam, built on DeepFace and OpenCV.

## Apps

### `emotion_gui_deepface.py`: live emotion detection

- Detects 7 emotions (neutral, happy, sad, angry, fear, disgust, surprise) with confidence scores
- Estimates age, gender and ethnicity
- Draws a live bounding box around each face
- Filters false positives by detection confidence and minimum face size
- Runs face detection every 0.1 s and the heavier analysis every 2 s on separate threads, so the GUI stays responsive

### `ai_laugh_trainer.py`: "try not to laugh"

Plays random images and audio while the webcam watches your face. It logs every emotion change to CSV and shows session stats, so you can see what made you laugh.

## Stack

Python, DeepFace (TensorFlow), OpenCV, Tkinter, Pillow, pygame, pandas, matplotlib.

## Running it

Requirements: Python 3.8+ and a webcam. A GPU is optional.

```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
python emotion_gui_deepface.py      # or: python ai_laugh_trainer.py
```

The DeepFace model weights download automatically on first run.

## Troubleshooting

- `check_gpu.py`: shows whether TensorFlow can see your GPU
- `diagnose_face_detection.py`: tests face detection on its own
- More fixes are in [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

## License

[MIT](LICENSE)
