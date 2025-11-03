import os
import time
import threading
import queue
import torch
import cv2
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from email_notifier import EmailNotifier
from ask_llm import ask_question
from collections import deque
from conform_llm import assess_incidents

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"

# Local model path
model_dir = r"D:\AIDS\cv_job_assignment\cctv\models\blip"

# Load model + processor
processor = BlipProcessor.from_pretrained(model_dir, local_files_only=True)
model = BlipForConditionalGeneration.from_pretrained(model_dir, local_files_only=True).to(device)

cap = cv2.VideoCapture(r"D:\AIDS\cv_job_assignment\cctv\input\Dramatic car crash caught on camera(720P_HD).mp4")

frame_interval = 24
frame_idx = 0
last_caption = None
last_caption_lock = threading.Lock()

alert_message = None
alert_until = 0.0
alert_lock = threading.Lock()
EMAIL_COOLDOWN_SEC = int(os.getenv("EMAIL_COOLDOWN_SEC", "60"))
_last_email_at: dict[str, float] = {}
_email_lock = threading.Lock()

# Background caption worker
frame_queue = queue.Queue(maxsize=2)
stop_event = threading.Event()
caption_history = deque(maxlen=50)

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
            inputs = processor(pil_img, return_tensors="pt").to(device)
            output = model.generate(**inputs, max_new_tokens=80)
            caption = processor.decode(output[0], skip_special_tokens=True)
            with last_caption_lock:
                last_caption = caption
            try:
                caption_history.append(caption)
            except Exception:
                pass
            lc = caption.lower()
            msg = None
            if "robbery" in lc:
                msg = "ALERT: Robbery detected"
            elif "crash" in lc or "accident" in lc or "collision" in lc:
                msg = "ALERT: Vehicle crash detected"
            elif "fire" in lc or "smoke" in lc or "flames" in lc:
                msg = "ALERT: Fire incident detected"
            if msg:
                with alert_lock:
                    global alert_message, alert_until
                    alert_message = msg
                    alert_until = time.time() + 5.0
                should_send = False
                now_ts = time.time()
                with _email_lock:
                    last = _last_email_at.get(msg, 0.0)
                    if now_ts - last >= EMAIL_COOLDOWN_SEC:
                        _last_email_at[msg] = now_ts
                        should_send = True
                if should_send:
                    try:
                        notifier.notify(
                            subject=os.getenv("EMAIL_SUBJECT_PREFIX", "CCTV ALERT"),
                            body=f"{msg} at {time.strftime('%Y-%m-%d %H:%M:%S')}\nCaption: {caption}"
                        )
                    except Exception:
                        pass
            print("\n🧠 Caption:\n", caption)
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

def llm_worker():
    while not stop_event.is_set():
        time.sleep(2.0)
        try:
            caps = list(caption_history)
            if len(caps) < 5:
                continue
            subset = caps[-5:]
            result = assess_incidents(subset)
            vals = list(result.values())
            if not any(v == "real" for v in vals):
                if len(caps) >= 10 and any(v == "unknown" for v in vals):
                    subset = caps[-10:]
                    result = assess_incidents(subset)
            trigger = None
            if result.get("robbery") == "real":
                trigger = "ALERT: Robbery detected"
            elif result.get("vehicle_crash") == "real":
                trigger = "ALERT: Vehicle crash detected"
            elif result.get("fire") == "real":
                trigger = "ALERT: Fire incident detected"
            if trigger:
                with alert_lock:
                    global alert_message, alert_until
                    alert_message = trigger
                    alert_until = time.time() + 5.0
                should_send = False
                now_ts = time.time()
                with _email_lock:
                    last = _last_email_at.get(trigger, 0.0)
                    if now_ts - last >= EMAIL_COOLDOWN_SEC:
                        _last_email_at[trigger] = now_ts
                        should_send = True
                if should_send:
                    try:
                        latest_caption = subset[-1] if subset else ""
                        notifier.notify(
                            subject=os.getenv("EMAIL_SUBJECT_PREFIX", "CCTV ALERT"),
                            body=f"{trigger} (LLM) at {time.strftime('%Y-%m-%d %H:%M:%S')}\nLast captions: {subset}\nLatest: {latest_caption}"
                        )
                    except Exception:
                        pass
        except Exception:
            pass
def chat_worker():
    while not stop_event.is_set():
        try:
            q = input("Ask (or 'exit'): ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q.lower() in ("q", "quit", "exit"):
            print("Type 'q' in the video window to quit the app.")
            continue
        try:
            ask_question(EVENT_FILE, q)
        except Exception:
            pass

worker = threading.Thread(target=caption_worker, daemon=True)
worker.start()
chat_thr = threading.Thread(target=chat_worker, daemon=True)
chat_thr.start()
notifier = EmailNotifier(
    smtp_host="smtp.gmail.com",
    smtp_port=587,
    smtp_user="eshwaresh55@gmail.com",
    smtp_pass="tfhr mqhc dumd zkoi",
    smtp_from="eshwaresh55@gmail.com",
    smtp_to=["eshwaresh55@gmail.com"],
    subject_prefix="CCTV ALERT",
)
notifier.start()
llm_thr = threading.Thread(target=llm_worker, daemon=True)
llm_thr.start()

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
        cv2.putText(frame, caption_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    now = time.time()
    with alert_lock:
        am = alert_message
        au = alert_until
    if am and now < au:
        overlay = frame.copy()
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = 0, 0, w, 70
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.putText(frame, am, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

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
try:
    notifier.stop()
except Exception:
    pass
cap.release()
cv2.destroyAllWindows()
