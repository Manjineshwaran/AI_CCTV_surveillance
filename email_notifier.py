import os
import queue
import threading
import time
import smtplib
import ssl
from email.message import EmailMessage

class EmailNotifier:
    def __init__(self,
                 smtp_host: str | None = None,
                 smtp_port: int | None = None,
                 smtp_user: str | None = None,
                 smtp_pass: str | None = None,
                 smtp_from: str | None = None,
                 smtp_to: list[str] | None = None,
                 subject_prefix: str | None = None,
                 max_queue: int = 50):
        self.smtp_host = smtp_host or os.getenv("SMTP_HOST", "smtp.gmail.com")
        self.smtp_port = int(smtp_port or os.getenv("SMTP_PORT", "587"))
        default_email = os.getenv("SMTP_USER") or os.getenv("SMTP_FROM") or os.getenv("SMTP_TO") or ""
        self.smtp_user = smtp_user or os.getenv("SMTP_USER", default_email)
        self.smtp_pass = smtp_pass or os.getenv("SMTP_PASS", "")
        self.smtp_from = smtp_from or os.getenv("SMTP_FROM", self.smtp_user)
        to_env = os.getenv("SMTP_TO", "")
        self.smtp_to = smtp_to or ([e.strip() for e in to_env.split(',') if e.strip()] if to_env else ([] if not default_email else [default_email]))
        self.subject_prefix = subject_prefix or os.getenv("EMAIL_SUBJECT_PREFIX", "CCTV ALERT")
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    def start(self):
        if self._thr and self._thr.is_alive():
            return
        self._thr = threading.Thread(target=self._worker, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop.set()
        # drain queue quickly without blocking shutdown
        t0 = time.time()
        while not self._q.empty() and (time.time() - t0) < 1.0:
            try:
                self._q.get_nowait()
                self._q.task_done()
            except Exception:
                break

    def notify(self, subject: str, body: str):
        try:
            self._q.put_nowait({"subject": subject, "body": body})
        except queue.Full:
            pass

    def _worker(self):
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if not (self.smtp_host and self.smtp_from and self.smtp_to and self.smtp_user and self.smtp_pass):
                    # Missing config; skip silently
                    continue
                msg = EmailMessage()
                msg["From"] = self.smtp_from
                msg["To"] = ", ".join(self.smtp_to)
                msg["Subject"] = item.get("subject", self.subject_prefix)
                msg.set_content(item.get("body", "Alert triggered"))
                context = ssl.create_default_context()
                with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
                    server.starttls(context=context)
                    server.login(self.smtp_user, self.smtp_pass)
                    server.send_message(msg)
            except Exception:
                # Never block caller due to email errors
                pass
            finally:
                try:
                    self._q.task_done()
                except Exception:
                    pass
