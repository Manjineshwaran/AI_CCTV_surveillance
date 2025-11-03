import os
import time
import threading
import queue
import torch
import cv2
from typing import Optional, Dict, Deque
from dataclasses import dataclass
from pathlib import Path
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from email_notifier import EmailNotifier
from ask_llm import ask_question
from collections import deque
from conform_llm import assess_incidents

@dataclass
class AppConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir: str = str(Path(__file__).parent / "models" / "blip")
    video_path: str = str(Path(__file__).parent / "input" / "Dramatic car crash caught on camera(720P_HD).mp4")
    # video_path: str = str(Path(__file__).parent / "input" / "vid-20251102-151722_DraaQIOq.mp4")
    frame_interval: int = 24
    email_cooldown_sec: int = int(os.getenv("EMAIL_COOLDOWN_SEC", "60"))
    event_file: str = str(Path(__file__).parent / "event")
    caption_history_size: int = 50
    frame_queue_size: int = 2
    alert_duration: float = 5.0

class CCTVMonitor:
    def __init__(self, config: AppConfig):
        self.config = config
        self.frame_idx = 0
        self.last_caption: Optional[str] = None
        self.last_caption_lock = threading.Lock()
        self.alert_message: Optional[str] = None
        self.alert_until: float = 0.0
        self.alert_lock = threading.Lock()
        self._last_email_at: Dict[str, float] = {}
        self._email_lock = threading.Lock()
        self.frame_queue: queue.Queue = queue.Queue(maxsize=config.frame_queue_size)
        self.stop_event = threading.Event()
        self.caption_history: Deque[str] = deque(maxlen=config.caption_history_size)
        
        # Initialize components
        self.processor = BlipProcessor.from_pretrained(config.model_dir, local_files_only=True)
        self.model = BlipForConditionalGeneration.from_pretrained(
            config.model_dir, local_files_only=True
        ).to(config.device)
        self.cap = cv2.VideoCapture(config.video_path)
        self.notifier = self._setup_notifier()

    def _setup_notifier(self) -> EmailNotifier:
        return EmailNotifier(
            smtp_host="smtp.gmail.com",
            smtp_port=587,
            smtp_user="eshwaresh55@gmail.com",
            smtp_pass="tfhr mqhc dumd zkoi",
            smtp_from="eshwaresh55@gmail.com",
            smtp_to=["eshwaresh55@gmail.com"],
            subject_prefix="CCTV ALERT",
        )

    def process_frame_caption(self, bgr_frame) -> None:
        try:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            inputs = self.processor(pil_img, return_tensors="pt").to(self.config.device)
            output = self.model.generate(**inputs, max_new_tokens=80)
            caption = self.processor.decode(output[0], skip_special_tokens=True)
            
            with self.last_caption_lock:
                self.last_caption = caption
            
            self.caption_history.append(caption)
            self._check_alert_conditions(caption)
            self._log_caption(caption)
        except Exception as e:
            print(f"Error processing frame: {e}")
        finally:
            self.frame_queue.task_done()

    def _check_alert_conditions(self, caption: str) -> None:
        lc = caption.lower()
        msg = None
        
        if "robbery" in lc:
            msg = "ALERT: Robbery detected"
        elif any(term in lc for term in ["crash", "accident", "collision"]):
            msg = "ALERT: Vehicle crash detected"
        elif any(term in lc for term in ["fire", "smoke", "flames"]):
            msg = "ALERT: Fire incident detected"
        
        if msg:
            self._trigger_alert(msg, caption)

    def _trigger_alert(self, message: str, caption: str) -> None:
        with self.alert_lock:
            self.alert_message = message
            self.alert_until = time.time() + self.config.alert_duration
        
        should_send = False
        now_ts = time.time()
        
        with self._email_lock:
            last = self._last_email_at.get(message, 0.0)
            if now_ts - last >= self.config.email_cooldown_sec:
                self._last_email_at[message] = now_ts
                should_send = True
        
        if should_send:
            try:
                self.notifier.notify(
                    subject=os.getenv("EMAIL_SUBJECT_PREFIX", "CCTV ALERT"),
                    body=f"{message} at {time.strftime('%Y-%m-%d %H:%M:%S')}\nCaption: {caption}"
                )
            except Exception as e:
                print(f"Failed to send notification: {e}")

    def _log_caption(self, caption: str) -> None:
        print("\n🧠 Caption:\n", caption)
        try:
            with open(self.config.event_file, "a", encoding="utf-8") as f:
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"{ts} - {caption}\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            print(f"Failed to log caption: {e}")

    def llm_worker(self) -> None:
        while not self.stop_event.is_set():
            time.sleep(2.0)
            try:
                self._process_llm_analysis()
            except Exception as e:
                print(f"Error in LLM worker: {e}")

    def _process_llm_analysis(self) -> None:
        caps = list(self.caption_history)
        if len(caps) < 5:
            return

        subset = caps[-5:]
        result = assess_incidents(subset)
        
        # Check if we need to analyze more context
        if not any(v == "real" for v in result.values()) and len(caps) >= 10 and any(v == "unknown" for v in result.values()):
            subset = caps[-10:]
            result = assess_incidents(subset)
        
        self._handle_llm_alerts(result, subset)

    def _handle_llm_alerts(self, result: dict, captions: list) -> None:
        trigger = None
        if result.get("robbery") == "real":
            trigger = "ALERT: Robbery detected"
        elif result.get("vehicle_crash") == "real":
            trigger = "ALERT: Vehicle crash detected"
        elif result.get("fire") == "real":
            trigger = "ALERT: Fire incident detected"
        
        if not trigger:
            return

        with self.alert_lock:
            self.alert_message = trigger
            self.alert_until = time.time() + self.config.alert_duration
        
        should_send = False
        now_ts = time.time()
        
        with self._email_lock:
            last = self._last_email_at.get(trigger, 0.0)
            if now_ts - last >= self.config.email_cooldown_sec:
                self._last_email_at[trigger] = now_ts
                should_send = True
        
        if should_send:
            try:
                latest_caption = captions[-1] if captions else ""
                self.notifier.notify(
                    subject=os.getenv("EMAIL_SUBJECT_PREFIX", "CCTV ALERT"),
                    body=f"{trigger} (LLM) at {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                         f"Last captions: {captions}\nLatest: {latest_caption}"
                )
            except Exception as e:
                print(f"Failed to send LLM alert: {e}")
    def chat_worker(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._handle_chat_input()
            except Exception as e:
                print(f"Error in chat worker: {e}")

    def _handle_chat_input(self) -> None:
        try:
            q = input("Ask (or 'exit'): ").strip()
        except EOFError:
            return
            
        if not q:
            return
            
        if q.lower() in ("q", "quit", "exit"):
            print("Type 'q' in the video window to quit the app.")
            return
            
        try:
            ask_question(self.config.event_file, q)
        except Exception as e:
            print(f"Error processing question: {e}")

    def _process_frame(self, frame, frame_idx: int) -> bool:
        # Queue frame for captioning at specified interval
        if frame_idx % self.config.frame_interval == 0:
            try:
                self.frame_queue.put_nowait(frame.copy())
            except queue.Full:
                pass
        
        # Display caption if available
        with self.last_caption_lock:
            caption_text = self.last_caption
            
        if caption_text:
            cv2.putText(frame, caption_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display alert if active
        self._display_alert_overlay(frame)
        
        # Show frame
        cv2.imshow("Frame", frame)
        return cv2.waitKey(self.wait_ms) & 0xFF != ord("q")

    def _display_alert_overlay(self, frame) -> None:
        now = time.time()
        with self.alert_lock:
            alert_msg = self.alert_message
            alert_end = self.alert_until
            
        if not alert_msg or now >= alert_end:
            return
            
        overlay = frame.copy()
        h, w = frame.shape[:2]
        cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 255), -1)
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.putText(frame, alert_msg, (10, 45), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    def _cleanup(self) -> None:
        self.stop_event.set()
        
        # Wait for frame queue to empty
        try:
            while not self.frame_queue.empty():
                time.sleep(0.01)
        except Exception as e:
            print(f"Error during cleanup: {e}")
        
        # Cleanup resources
        try:
            self.notifier.stop()
        except Exception as e:
            print(f"Error stopping notifier: {e}")
            
        self.cap.release()
        cv2.destroyAllWindows()

    def _start_workers(self) -> None:
        # Start caption worker
        self.caption_worker_thread = threading.Thread(
            target=self._caption_worker_loop,
            daemon=True
        )
        self.caption_worker_thread.start()
        
        # Start chat worker
        self.chat_thread = threading.Thread(
            target=self.chat_worker,
            daemon=True
        )
        self.chat_thread.start()
        
        # Start notifier
        self.notifier.start()
        
        # Start LLM worker
        self.llm_thread = threading.Thread(
            target=self.llm_worker,
            daemon=True
        )
        self.llm_thread.start()

    def _caption_worker_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=0.1)
                self.process_frame_caption(frame)
            except queue.Empty:
                continue

    def run(self) -> None:
        # Calculate FPS timing
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 else 30.0
        self.wait_ms = max(1, int(1000.0 / fps))
        
        # Start all worker threads
        self._start_workers()
        
        # Main video processing loop
        frame_idx = 0
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                break
                
            if not self._process_frame(frame, frame_idx):
                break
                
            frame_idx += 1
        
        # Cleanup resources
        self._cleanup()

def main():
    config = AppConfig()
    monitor = CCTVMonitor(config)
    monitor.run()

if __name__ == "__main__":
    main()
