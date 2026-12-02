#!/usr/bin/env python3
"""
ai_laugh_trainer.py
Versi lengkap: random image+audio player + webcam emotion detection + logging + stats.
"""
import os
import random
import threading
import time
import json
import csv
from datetime import datetime
from collections import defaultdict, deque

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# audio
import pygame

# Try DeepFace first, fallback to FER
USE_DEEPFACE = False
USE_FER = False
try:
    from deepface import DeepFace
    USE_DEEPFACE = True
except Exception:
    try:
        from fer import FER
        USE_FER = True
    except Exception:
        USE_FER = False

# ---------- Configuration ----------
OUTPUT_DIR = "session_output"
LOG_CSV = os.path.join(OUTPUT_DIR, "session_log.csv")
LOG_JSON = os.path.join(OUTPUT_DIR, "session_log.json")
WEBCAM_RECORD = True              # rekam webcam selama sesi
WEBCAM_RECORD_FILE = os.path.join(OUTPUT_DIR, "webcam_session.avi")
EMOTION_THRESHOLD = 0.65          # threshold untuk mendeteksi 'happy' atau 'joy'
HAPPY_LABELS = {"happy", "joy", "surprise"}  # treat surprise sometimes as positive
SAMPLE_RATE_FPS = 5               # cari emosi setiap N frame (untuk performa)
# -----------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global state
state = {
    "running": False,
    "media_list": [],
    "audio_list": [],
    "current_media": None,
    "log": [],
    "start_time": None,
    "webcam_writer": None,
    "frame_size": None
}

# Initialize pygame mixer for audio
pygame.mixer.init()

# Initialize emotion detector
detector = None
if USE_DEEPFACE:
    # DeepFace analyze is slower; we'll use verify/analyze on resized frames
    print("Using DeepFace for emotion detection.")
elif USE_FER:
    detector = FER(mtcnn=True)
    print("Using FER for emotion detection.")
else:
    print("No emotion detection library found. Install deepface or fer to enable detection.")

# ---------------- Utility functions ----------------
def find_media_dirs():
    """Ask user to select image & audio folders; fallback to current folder structure."""
    root = tk.Tk()
    root.withdraw()
    img_dir = filedialog.askdirectory(title="Pilih folder gambar (images)")
    audio_dir = filedialog.askdirectory(title="Pilih folder audio (audio)")
    root.destroy()
    return img_dir, audio_dir

def collect_files(img_dir, audio_dir):
    imgs = []
    auds = []
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        imgs += [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.lower().endswith(ext)]
    for ext in (".mp3", ".wav", ".ogg", ".flac"):
        auds += [os.path.join(audio_dir, f) for f in os.listdir(audio_dir) if f.lower().endswith(ext)]
    return imgs, auds

def log_event(image, audio, detected_emotion, confidence, timestamp, frame_idx=None):
    entry = {
        "image": os.path.basename(image) if image else None,
        "audio": os.path.basename(audio) if audio else None,
        "detected_emotion": detected_emotion,
        "confidence": float(confidence) if confidence is not None else None,
        "timestamp": timestamp,
        "frame_index": frame_idx
    }
    state["log"].append(entry)
    # append to CSV
    write_mode = "a" if os.path.exists(LOG_CSV) else "w"
    with open(LOG_CSV, write_mode, newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(entry.keys()))
        if write_mode == "w":
            writer.writeheader()
        writer.writerow(entry)

def flush_json_log():
    with open(LOG_JSON, "w", encoding="utf-8") as f:
        json.dump(state["log"], f, ensure_ascii=False, indent=2)

# ---------- Emotion detection helpers ----------
def analyze_frame_deepface(frame_bgr):
    # DeepFace expects RGB
    try:
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # reduce size for speed
        small = cv2.resize(img_rgb, (0,0), fx=0.5, fy=0.5)
        res = DeepFace.analyze(small, actions=['emotion'], enforce_detection=False)
        # DeepFace returns dict with 'emotion' map
        if isinstance(res, list):
            res = res[0]
        emotions = res.get("emotion", {})
        if emotions:
            label = max(emotions, key=emotions.get)
            conf = emotions[label] / 100.0  # DeepFace gives percent
            return label.lower(), conf
    except Exception as e:
        # print("DeepFace error:", e)
        return None, None
    return None, None

def analyze_frame_fer(frame_bgr):
    try:
        # FER expects RGB
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # detect_emotions returns list of dicts per face
        results = detector.detect_emotions(img_rgb)
        if not results:
            return None, None
        # use the largest face
        best = max(results, key=lambda r: r["box"][2]*r["box"][3])
        emotions = best["emotions"]
        label = max(emotions, key=emotions.get)
        conf = emotions[label]
        return label.lower(), conf
    except Exception:
        return None, None

def detect_emotion(frame_bgr):
    if USE_DEEPFACE:
        return analyze_frame_deepface(frame_bgr)
    elif USE_FER:
        return analyze_frame_fer(frame_bgr)
    else:
        return None, None

# ---------------- GUI and playback ----------------
class App:
    def __init__(self, master):
        self.master = master
        master.title("AI Laugh Trainer - Versi Lengkap")
        self.frame = tk.Frame(master)
        self.frame.pack(fill=tk.BOTH, expand=True)

        # Controls
        ctrl = tk.Frame(self.frame)
        ctrl.pack(side=tk.TOP, fill=tk.X)

        self.load_btn = tk.Button(ctrl, text="Load Media", command=self.load_media)
        self.load_btn.pack(side=tk.LEFT)

        self.start_btn = tk.Button(ctrl, text="Start Session", command=self.start_session, state=tk.NORMAL)
        self.start_btn.pack(side=tk.LEFT)

        self.stop_btn = tk.Button(ctrl, text="Stop Session", command=self.stop_session, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT)

        self.next_btn = tk.Button(ctrl, text="Next (skip)", command=self.skip_media, state=tk.DISABLED)
        self.next_btn.pack(side=tk.LEFT)

        self.stats_btn = tk.Button(ctrl, text="Show Stats", command=self.show_stats, state=tk.NORMAL)
        self.stats_btn.pack(side=tk.LEFT)

        # image display
        self.canvas = tk.Canvas(self.frame, width=640, height=480, bg="black")
        self.canvas.pack(side=tk.TOP, padx=5, pady=5)

        # status
        self.status_var = tk.StringVar(value="Idle")
        self.status_label = tk.Label(self.frame, textvariable=self.status_var)
        self.status_label.pack(side=tk.TOP, fill=tk.X)

        # internal
        self.current_image = None
        self.current_audio = None
        self.media_queue = deque()
        self.session_thread = None
        self.webcam_thread = None

        # webcam capture handle
        self.cap = None
        self.frame_idx = 0

    def load_media(self):
        img_dir, audio_dir = find_media_dirs()
        if not img_dir or not audio_dir:
            messagebox.showerror("Error", "Folder gambar atau audio tidak dipilih.")
            return
        imgs, auds = collect_files(img_dir, audio_dir)
        if not imgs or not auds:
            messagebox.showerror("Error", "Tidak menemukan file gambar atau audio di folder yang dipilih.")
            return
        state["media_list"] = imgs
        state["audio_list"] = auds
        random.shuffle(state["media_list"])
        random.shuffle(state["audio_list"])
        self.status_var.set(f"Loaded {len(imgs)} images and {len(auds)} audios.")
        self.next_btn.config(state=tk.NORMAL)
        self.start_btn.config(state=tk.NORMAL)

    def start_session(self):
        if not state["media_list"] or not state["audio_list"]:
            messagebox.showerror("Error", "Belum memuat media. Klik Load Media.")
            return
        state["running"] = True
        state["start_time"] = time.time()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.next_btn.config(state=tk.NORMAL)
        self.session_thread = threading.Thread(target=self.session_loop, daemon=True)
        self.session_thread.start()
        # start webcam thread
        self.webcam_thread = threading.Thread(target=self.webcam_loop, daemon=True)
        self.webcam_thread.start()

    def stop_session(self):
        state["running"] = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.next_btn.config(state=tk.DISABLED)
        self.status_var.set("Stopping... flushing logs.")
        flush_json_log()
        self.status_var.set("Stopped. Logs saved to " + OUTPUT_DIR)
        # release webcam
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        # release audio
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass

    def skip_media(self):
        # stop current audio and let session loop pick next
        pygame.mixer.music.stop()

    def session_loop(self):
        # iterate until user stops; pick random pairs
        imgs = state["media_list"]
        auds = state["audio_list"]
        i = 0
        while state["running"]:
            # pick random
            img = random.choice(imgs)
            aud = random.choice(auds)
            state["current_media"] = (img, aud)
            self.display_image(img)
            self.play_audio(aud)
            self.status_var.set(f"Playing: {os.path.basename(img)} + {os.path.basename(aud)}")
            # wait while audio is playing, check stop signal periodically
            while pygame.mixer.music.get_busy() and state["running"]:
                time.sleep(0.1)
            # short pause between items
            time.sleep(0.4)
            i += 1
        # session finished: finalize
        flush_json_log()

    def display_image(self, img_path):
        try:
            pil = Image.open(img_path)
            # resize to canvas size while maintaining aspect
            canvas_w = self.canvas.winfo_width() or 640
            canvas_h = self.canvas.winfo_height() or 480
            pil.thumbnail((canvas_w, canvas_h), Image.ANTIALIAS)
            self.current_image = ImageTk.PhotoImage(pil)
            self.canvas.delete("all")
            self.canvas.create_image(canvas_w//2, canvas_h//2, image=self.current_image)
        except Exception as e:
            print("Display image error:", e)

    def play_audio(self, audio_path):
        try:
            pygame.mixer.music.load(audio_path)
            pygame.mixer.music.play()
        except Exception as e:
            print("Play audio error:", e)

    def webcam_loop(self):
        # open webcam
        self.cap = cv2.VideoCapture(0)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        state["frame_size"] = (width, height)
        # writer
        if WEBCAM_RECORD:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            writer = cv2.VideoWriter(WEBCAM_RECORD_FILE, fourcc, 20.0, (width, height))
            state["webcam_writer"] = writer
        frame_count = 0
        while state["running"] and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            frame_count += 1
            # write full frame if recording
            if WEBCAM_RECORD and state["webcam_writer"] is not None:
                state["webcam_writer"].write(frame)
            # detect at lower sample rate for speed
            if frame_count % SAMPLE_RATE_FPS == 0:
                label, conf = detect_emotion(frame)
                tstamp = time.time() - state["start_time"] if state["start_time"] else time.time()
                # map label to positive reaction
                is_happy = False
                if label:
                    if label in HAPPY_LABELS and conf is not None and conf >= EMOTION_THRESHOLD:
                        is_happy = True
                # log regardless if we have label (for timeline)
                log_event(
                    image=state["current_media"][0] if state["current_media"] else None,
                    audio=state["current_media"][1] if state["current_media"] else None,
                    detected_emotion=label,
                    confidence=conf,
                    timestamp=round(tstamp, 3),
                    frame_idx=frame_count
                )
                # If happy, produce short console message (or additional actions)
                if is_happy:
                    print(f"[REACTION] happy detected (conf={conf:.2f}) at t={tstamp:.2f}s for media {state['current_media']}")
            # small sleep to yield CPU
            cv2.waitKey(1)
        # cleanup
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
        if state.get("webcam_writer"):
            try:
                state["webcam_writer"].release()
            except Exception:
                pass

    def show_stats(self):
        # read log and produce simple stats
        if not os.path.exists(LOG_CSV):
            messagebox.showinfo("Stats", "Belum ada log. Jalankan sesi dulu.")
            return
        df = pd.read_csv(LOG_CSV)
        # count happy occurrences per media pair
        # define 'happy' per our rule
        def is_positive(row):
            lbl = str(row.get("detected_emotion", "")).lower()
            conf = float(row.get("confidence") or 0)
            return lbl in HAPPY_LABELS and conf >= EMOTION_THRESHOLD
        df["is_positive"] = df.apply(is_positive, axis=1)
        summary_img = df.groupby("image")["is_positive"].sum().sort_values(ascending=False).head(10)
        summary_aud = df.groupby("audio")["is_positive"].sum().sort_values(ascending=False).head(10)

        # Plot top images and audios
        plt.figure(figsize=(10,4))
        summary_img.plot(kind="bar")
        plt.title("Top images that triggered positive reactions")
        plt.tight_layout()
        img_plot_file = os.path.join(OUTPUT_DIR, "top_images.png")
        plt.savefig(img_plot_file)
        plt.close()

        plt.figure(figsize=(10,4))
        summary_aud.plot(kind="bar")
        plt.title("Top audios that triggered positive reactions")
        plt.tight_layout()
        aud_plot_file = os.path.join(OUTPUT_DIR, "top_audios.png")
        plt.savefig(aud_plot_file)
        plt.close()

        # Time series of reactions
        if "timestamp" in df.columns:
            df_ts = df.groupby("timestamp")["is_positive"].sum()
            plt.figure(figsize=(10,3))
            df_ts.plot()
            plt.title("Reaction timeline (positive counts by timestamp)")
            plt.tight_layout()
            times_plot_file = os.path.join(OUTPUT_DIR, "reaction_timeline.png")
            plt.savefig(times_plot_file)
            plt.close()
        # show summary dialog with saved plot paths
        msg = f"Grafik disimpan:\n{img_plot_file}\n{aud_plot_file}\n"
        if os.path.exists(os.path.join(OUTPUT_DIR, "reaction_timeline.png")):
            msg += os.path.join(OUTPUT_DIR, "reaction_timeline.png")
        messagebox.showinfo("Stats saved", msg)

# ---------------- Main entry ----------------
def main():
    root = tk.Tk()
    app = App(root)
    root.geometry("800x700")
    root.mainloop()

if __name__ == "__main__":
    main()
