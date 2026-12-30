"""Non-blocking JSONL event log. Recognition threads only enqueue; a writer thread
does the I/O. No images or video are ever written."""
import json
import queue
import threading
import time
from collections import deque


class EventLogger:
    def __init__(self, path, recent=200):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue(maxsize=10000)
        self.recent = deque(maxlen=recent)
        self.lock = threading.Lock()
        self.dropped = 0
        self.seq = 0
        threading.Thread(target=self._run, daemon=True, name="logger").start()

    def log(self, event):
        with self.lock:
            self.seq += 1
            e = {"seq": self.seq, "wall_time": round(time.time(), 3), **event}
            self.recent.append(e)
        try:
            self.q.put_nowait(e)
        except queue.Full:
            self.dropped += 1

    def recent_events(self, n=50):
        with self.lock:
            return list(self.recent)[-n:]

    def new_session(self, info):
        self.log({"type": "session", **info})

    def _run(self):
        with open(self.path, "a", encoding="utf-8") as f:
            while True:
                e = self.q.get()
                f.write(json.dumps(e, default=str) + "\n")
                if self.q.empty():
                    f.flush()
