"""Background jobs, so a long tool call returns before the client times out.

A tool submits its work as a job and waits up to ``wait_seconds``. If the job
finishes in that time the tool returns its result directly; otherwise it
returns the job's ID, and the ``job`` tool reports progress, the result, or
cancels it.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

log = logging.getLogger("opal_studio.mcp.jobs")

#: Upper bound on how long one tool call waits for its job.
MAX_WAIT_SECONDS = 120.0


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    title: str
    state: str = "running"             # running | done | failed | cancelled
    result: str = ""
    error: str = ""
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None
    lines: deque = field(default_factory=lambda: deque(maxlen=200))
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    _done: threading.Event = field(default_factory=threading.Event, repr=False)

    # ── For the work function ───────────────────────────────────────────────
    def step(self, message: str) -> None:
        """Record progress; stops the job here if it has been cancelled."""
        self.check()
        stamp = time.strftime("%H:%M:%S")
        self.lines.append(f"{stamp} {message}")
        log.info("[%s] %s", self.id, message)

    def check(self) -> None:
        if self._cancel.is_set():
            raise JobCancelled()

    # ── For the tools ───────────────────────────────────────────────────────
    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, seconds: float) -> bool:
        return self._done.wait(max(0.0, min(float(seconds), MAX_WAIT_SECONDS)))

    def elapsed(self) -> float:
        return (self.finished or time.time()) - self.started

    def status_text(self, log_lines: int = 5) -> str:
        head = f"Job {self.id} ({self.title}): {self.state}, {self.elapsed():.1f}s"
        parts = [head]
        if self.state == "failed":
            parts.append(f"Error: {self.error}")
        recent = list(self.lines)[-log_lines:]
        if recent and self.state != "done":
            parts.append("Recent log:\n" + "\n".join(f"  {l}" for l in recent))
        if self.state == "done":
            parts.append(self.result)
        return "\n".join(parts)


class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._next = 1

    def submit(self, title: str, work: Callable[[Job], str]) -> Job:
        with self._lock:
            job = Job(f"J{self._next}", title)
            self._next += 1
            self._jobs[job.id] = job

        def run():
            try:
                job.result = work(job) or ""
                job.state = "cancelled" if job._cancel.is_set() else "done"
            except JobCancelled:
                job.state = "cancelled"
            except Exception as exc:
                job.state = "failed"
                job.error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, ValueError) else str(exc)
                job.lines.append(traceback.format_exc())
                log.exception("[%s] %s failed", job.id, title)
            finally:
                job.finished = time.time()
                job._done.set()

        threading.Thread(target=run, name=f"opal-job-{job.id}", daemon=True).start()
        return job

    def get(self, ref: str) -> Job:
        with self._lock:
            job = self._jobs.get(ref.strip().upper())
        if job is None:
            raise ValueError(f"no job {ref!r}; jobs: {', '.join(self._jobs) or 'none'}")
        return job

    def all(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def cancel(self, ref: str) -> Job:
        job = self.get(ref)
        if not job.done:
            job._cancel.set()
            job.lines.append("cancel requested; stops at its next step")
        return job
