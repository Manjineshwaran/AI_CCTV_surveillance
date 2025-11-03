# main.py
import os
import time
import json
import cv2
import threading
import argparse
import queue
from generate_captions import  caption_image_path
from ask_llm import ask_question

video = "0"
force_stream = True  # always stream (works for both files and cameras)
frame_dir = "frames"
captions_json = "captions/result.json"
captions_jsonl = "captions/result.jsonl"
transcript_txt = "transcripts/result.txt"
merged_txt = "merged_data/context.txt"
alerts_jsonl = "alerts/events.jsonl"
alerts_snap_dir = "alerts/snaps"

def _ensure_dirs():
    os.makedirs(os.path.dirname(captions_json), exist_ok=True)
    os.makedirs(os.path.dirname(transcript_txt), exist_ok=True)
    os.makedirs(os.path.dirname(merged_txt), exist_ok=True)
    os.makedirs(frame_dir, exist_ok=True)
    os.makedirs(os.path.dirname(alerts_jsonl), exist_ok=True)
    os.makedirs(alerts_snap_dir, exist_ok=True)

def _append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def _write_rolling_context(from_jsonl, to_txt, limit=200):
    if not os.path.exists(from_jsonl):
        return
    try:
        with open(from_jsonl, "r", encoding="utf-8") as f:
            lines = f.readlines()[-limit:]
        captions = []
        for line in lines:
            try:
                obj = json.loads(line)
                captions.append(obj.get("caption", ""))
            except Exception:
                continue
        with open(to_txt, "w", encoding="utf-8") as out:
            out.write("\n".join(captions))
    except Exception:
        pass

def _to_source(v):
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.isdigit():
        return int(v)
    return v

_ALERTS = {
    "fire": ["fire", "flame", "smoke", "burning", "explosion", "blast"],
    "robbery": ["robbery", "robber", "steal", "theft", "thief"],
    "vehicle_crash": ["crash", "collision", "accident", "wreck"],
}
_ALERT_COOLDOWN = {
    "fire": 30,
    "robbery": 60,
    "vehicle_crash": 60,
}
_last_alert_ts = {k: 0 for k in _ALERTS}
_overlay_text = ""
_overlay_until = 0.0

def _detect_alerts_from_caption(text):
    t = text.lower()
    hits = []
    for label, keys in _ALERTS.items():
        if any(k in t for k in keys):
            hits.append(label)
    return hits

def _emit_alert(label, caption, ts, image_path):
    global _overlay_text, _overlay_until
    now = time.time()
    last = _last_alert_ts.get(label, 0)
    if now - last < _ALERT_COOLDOWN.get(label, 30):
        return
    _last_alert_ts[label] = now
    try:
        snap_name = f"{label}_{ts}.jpg"
        snap_path = os.path.join(alerts_snap_dir, snap_name)
        if os.path.exists(image_path):
            img = cv2.imread(image_path)
            if img is not None:
                cv2.imwrite(snap_path, img)
        _append_jsonl(alerts_jsonl, {"type": label, "ts": ts, "caption": caption, "snapshot": snap_name})
    except Exception:
        pass
    msg = f"[ALERT] {label.upper()} detected at {ts}: {caption}"
    print(msg, flush=True)
    _overlay_text = f"ALERT: {label.upper()}"
    _overlay_until = time.time() + 10.0

def _caption_worker(proc_queue, context_limit, stop_event=None):
    try:
        while True:
            if stop_event is not None and stop_event.is_set() and proc_queue.empty():
                break
            try:
                batch = proc_queue.get(timeout=0.2)
            except Exception:
                continue
            try:
                if not batch:
                    continue
                print(f"[CAPTION] Processing batch of {len(batch)} frames...", flush=True)
                for fname, fpath, ts in batch:
                    caption = caption_image_path(fpath)
                    _append_jsonl(captions_jsonl, {"frame": fname, "ts": ts, "caption": caption})
                    hits = _detect_alerts_from_caption(caption)
                    if hits:
                        print(f"[ALERT-DEBUG] Caption matched {hits}: {caption}", flush=True)
                    for lbl in hits:
                        _emit_alert(lbl, caption, ts, fpath)
                print(f"[CAPTION] Appended captions to {captions_jsonl}", flush=True)
                _write_rolling_context(captions_jsonl, merged_txt, limit=context_limit)
                print(f"[CONTEXT] Updated rolling context at {merged_txt}", flush=True)
            finally:
                proc_queue.task_done()
    except Exception:
        pass

def stream_mode(source, sample_every_secs=2, batch_size=2, context_limit=200, question_interval_secs=60, stop_event=None, loop_file=True):
    _ensure_dirs()
    print(f"[STREAM] Opening source: {source}", flush=True)
    source = r"D:\AIDS\cv_job_assignment\cctv\input\Realistic Highway Car Crashes _11(720P_HD).mp4"
    cap = cv2.VideoCapture(_to_source(source))
    if not cap.isOpened():
        raise RuntimeError("Failed to open CCTV source")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        print(f"[STREAM] Source opened. FPS={fps:.2f}, Resolution={w}x{h}", flush=True)
    except Exception:
        pass
    delay_ms = 1
    try:
        eff_fps = fps if fps and fps > 0 else 30.0
        delay_ms = max(1, int(1000.0 / eff_fps))
    except Exception:
        delay_ms = 33
    last_sample = 0.0
    batch = []
    proc_queue = queue.Queue()
    worker = threading.Thread(target=_caption_worker, args=(proc_queue, context_limit, stop_event), daemon=True)
    worker.start()
    last_question = time.time()
    is_file_source = isinstance(source, str) and os.path.exists(source)
    fail_count = 0
    last_heartbeat = time.time()
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            ok, frame = cap.read()
            if not ok:
                fail_count += 1
                if is_file_source:
                    if loop_file:
                        print("[STREAM] Reached end of file. Looping to start...", flush=True)
                        cap.release()
                        cap = cv2.VideoCapture(_to_source(source))
                        time.sleep(0.1)
                        continue
                    else:
                        print("[STREAM] End of file or cannot read more frames; stopping.", flush=True)
                        break
                if fail_count % 25 == 0:
                    print("[STREAM] Read failure on stream, attempting to reconnect...", flush=True)
                    cap.release()
                    time.sleep(0.5)
                    cap = cv2.VideoCapture(_to_source(source))
                time.sleep(0.2)
                continue
            if _overlay_text and time.time() < _overlay_until:
                try:
                    cv2.putText(
                        frame,
                        _overlay_text,
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.4,
                        (0, 0, 255),
                        3,
                        lineType=cv2.LINE_AA,
                    )
                except Exception:
                    pass
            cv2.imshow("CCTV Preview - press 'q' to quit", frame)
            if cv2.waitKey(delay_ms) & 0xFF == ord('q'):
                if stop_event is not None:
                    stop_event.set()
                break
            now = time.time()
            if now - last_heartbeat >= 10:
                print(f"[STREAM] Running... batch={len(batch)}/{batch_size}", flush=True)
                last_heartbeat = now
            if now - last_sample >= sample_every_secs:
                ts = int(now)
                fname = f"frame_{ts}.jpg"
                fpath = os.path.join(frame_dir, fname)
                cv2.imwrite(fpath, frame)
                batch.append((fname, fpath, ts))
                print(f"[STREAM] Sampled frame {fname}; batch={len(batch)}/{batch_size}", flush=True)
                last_sample = now
            if len(batch) >= batch_size:
                proc_queue.put(batch.copy())
                batch.clear()
                print(f"[CAPTION] Enqueued batch for background processing. Queue size={proc_queue.qsize()}", flush=True)
            if time.time() - last_question >= question_interval_secs:
                if os.path.exists(merged_txt):
                    print("[Q&A] Running periodic question on current context...", flush=True)
                    ask_question(merged_txt, "Was there any fight or fire in the video?")
                last_question = time.time()
    finally:
        cap.release()
        try:
            if stop_event is not None:
                stop_event.set()
            proc_queue.join()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("[STREAM] Clean shutdown.", flush=True)

def _parse_args():
    p = argparse.ArgumentParser(description="CCTV/Video streaming with captions, alerts, and Q&A")
    p.add_argument("--source", default=None, help="Camera index (e.g., 0), RTSP URL, or video file path")
    p.add_argument("--sample-every", type=float, default=2.0, help="Seconds between sampled frames")
    p.add_argument("--batch-size", type=int, default=10, help="Frames per captioning batch")
    p.add_argument("--context-limit", type=int, default=200, help="Number of latest captions kept in context")
    p.add_argument("--question-interval", type=int, default=60, help="Seconds between periodic default question runs")
    p.add_argument("--loop-file", action="store_true", help="Loop video files when reaching EOF")
    n= p.parse_args()
    print("n",n)
    exit()
    return p.parse_args()

if __name__ == "__main__":
    args = _parse_args()
    src = args.source if args.source is not None else video
    _ensure_dirs()
    stop_evt = threading.Event()
    t = threading.Thread(
        target=stream_mode,
        args=(src,),
        kwargs=dict(
            sample_every_secs=args.sample_every,
            batch_size=args.batch_size,
            context_limit=args.context_limit,
            question_interval_secs=args.question_interval,
            stop_event=stop_evt,
            loop_file=args.loop_file or True,
        ),
        daemon=True,
    )
    t.start()
    print("[INPUT] Type your question anytime and press Enter. Type 'exit' to stop.", flush=True)
    try:
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                q = "exit"
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                print("[INPUT] Exiting...", flush=True)
                stop_evt.set()
                t.join(timeout=2)
                break
            if not os.path.exists(merged_txt):
                print("[INPUT] Waiting for context to be built... ask again in a moment.", flush=True)
                continue
            ask_question(merged_txt, q)
    except KeyboardInterrupt:
        print("[INPUT] KeyboardInterrupt. Shutting down...", flush=True)
        stop_evt.set()
        t.join(timeout=2)
