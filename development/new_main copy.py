import os
import time
import threading
import queue
import torch
import cv2
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"

# Local model path
model_dir = r"D:\AIDS\cv_job_assignment\cctv\models\blip"

# Load model + processor
processor = BlipProcessor.from_pretrained(model_dir, local_files_only=True)
model = BlipForConditionalGeneration.from_pretrained(model_dir, local_files_only=True).to(device)

cap = cv2.VideoCapture(r"D:\AIDS\cv_job_assignment\cctv\input\Realistic Highway Car Crashes _11(720P_HD).mp4")

frame_interval = 24
frame_idx = 0
last_caption = None
last_caption_lock = threading.Lock()

# Background caption worker
frame_queue = queue.Queue(maxsize=2)
stop_event = threading.Event()

# Path to store captions (append if exists)
EVENT_FILE = os.path.join(os.path.dirname(__file__), "event")

def caption_worker():
    global last_caption
    while not stop_event.is_set():
        try:
            bgr = frame_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            inputs = processor(pil_img, text="A detailed and descriptive caption of the scene:", return_tensors="pt").to(device)
            output = model.generate(
                **inputs,
                num_beams=5,
                max_new_tokens=80,
                min_new_tokens=20,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
                length_penalty=1.0,
                early_stopping=True,
            )
            caption = processor.decode(output[0], skip_special_tokens=True).strip()
            if caption and caption[-1] not in ".!?":
                caption = caption + "."
            with last_caption_lock:
                last_caption = caption
            print("\n🧠 Caption:\n", caption)
            # Append caption to the 'event' file instantly
            try:
                with open(EVENT_FILE, "a", encoding="utf-8") as f:
                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    f.write(f"{ts} - {caption}\n")
                    f.flush()
                    os.fsync(f.fileno())
            except Exception:
                pass
        finally:
            frame_queue.task_done()

worker = threading.Thread(target=caption_worker, daemon=True)
worker.start()

# Target FPS timing
fps = cap.get(cv2.CAP_PROP_FPS)
fps = fps if fps and fps > 0 else 30.0
wait_ms = max(1, int(1000.0 / fps))

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    if frame_idx % frame_interval == 0:
        try:
            frame_queue.put_nowait(frame.copy())
        except queue.Full:
            pass
    
    with last_caption_lock:
        caption_text = last_caption
    if caption_text:
        max_chars = 70
        words = caption_text.split()
        lines = []
        current = []
        for w in words:
            candidate = (" ".join(current + [w])).strip()
            if len(candidate) <= max_chars:
                current.append(w)
            else:
                if current:
                    lines.append(" ".join(current))
                current = [w]
        if current:
            lines.append(" ".join(current))
        y = 30
        for ln in lines[:4]:
            cv2.putText(frame, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            y += 30

    cv2.imshow("Frame", frame)
    if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
        break
    
    frame_idx += 1

# Cleanup
stop_event.set()
try:
    while not frame_queue.empty():
        time.sleep(0.01)
except Exception:
    pass
cap.release()
cv2.destroyAllWindows()
