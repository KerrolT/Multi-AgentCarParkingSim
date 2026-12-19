"""A small progress bar for long experiment runs. Standard library only.

In a terminal it redraws one line in place:
    warm-up [##########--------------------]  34%  1280/3750  1m05s elapsed, ~2m06s left
When output goes to a file or pipe, it prints a plain line every 10% instead.

It also keeps a small JSON status file up to date (about once a second), so
a run can be checked from outside: by Claude, or by the Claude Code status
line. Default: ~/.local/state/claude-runs/MA-CPS.json. Set the environment
variable CLAUDE_RUNS_OFF=1 to turn the file off.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


PROJECT = "MA-CPS"
STATUS_DIR = os.path.join(os.environ.get("XDG_STATE_HOME")
                          or os.path.expanduser("~/.local/state"), "claude-runs")


def _clock(seconds):
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds}s"


class Progress:
    """total: amount of work. update(n) after each piece is done.

    Work can be weighted: a job that runs 33 simulations can count as 33,
    so the time estimate stays honest when jobs differ in size.
    """

    def __init__(self, total, label="", width=30, stream=None):
        self.total = max(total, 1)
        self.label = label
        self.width = width
        self.stream = stream or sys.stderr
        self.tty = self.stream.isatty()
        self.done = 0
        self.start = time.monotonic()
        self._last_draw = 0.0
        self._last_tenth = -1
        self._last_write = 0.0
        self.status_path = (None if os.environ.get("CLAUDE_RUNS_OFF")
                            else os.path.join(STATUS_DIR, PROJECT + ".json"))
        self._draw(force=True)
        self._write_status("running", force=True)

    def update(self, n=1):
        self.done = min(self.done + n, self.total)
        self._draw(force=self.done == self.total)
        self._write_status("running")

    def _write_status(self, state, force=False):
        """Atomic write (temp file + rename), so a reader never sees half."""
        now = time.monotonic()
        if self.status_path is None or not (force or now - self._last_write >= 1):
            return
        self._last_write = now
        elapsed = now - self.start
        left = (elapsed / self.done * (self.total - self.done)
                if 0 < self.done < self.total else None)
        status = {
            "project": PROJECT,
            "script": os.path.basename(sys.argv[0]) or "python",
            "label": self.label,
            "state": state,                     # running, done or failed
            "done": self.done, "total": self.total,
            "pct": int(100 * self.done / self.total),
            "elapsed": _clock(elapsed),
            "left": "~" + _clock(left) if left is not None else "",
            "elapsed_s": round(elapsed, 1),
            "left_s": round(left, 1) if left is not None else None,
            "pid": os.getpid(),
            "updated": time.time(),
        }
        try:
            os.makedirs(STATUS_DIR, exist_ok=True)
            tmp = f"{self.status_path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(status, f)
            os.replace(tmp, self.status_path)
        except OSError:
            pass    # a status file must never break an experiment

    def _line(self):
        frac = self.done / self.total
        elapsed = time.monotonic() - self.start
        filled = int(frac * self.width)
        bar = "#" * filled + "-" * (self.width - filled)
        text = f"{self.label} [{bar}] {frac:4.0%}  {self.done}/{self.total}"
        text += f"  {_clock(elapsed)} elapsed"
        if 0 < self.done < self.total:
            left = elapsed / self.done * (self.total - self.done)
            text += f", ~{_clock(left)} left"
        return text

    def _draw(self, force=False):
        now = time.monotonic()
        if self.tty:
            if force or now - self._last_draw >= 0.1:
                self.stream.write("\r" + self._line() + "\033[K")
                self.stream.flush()
                self._last_draw = now
        else:
            tenth = int(10 * self.done / self.total)
            if tenth != self._last_tenth:
                self.stream.write(self._line() + "\n")
                self.stream.flush()
                self._last_tenth = tenth

    def close(self, state="done"):
        self._write_status(state, force=True)
        if self.tty:
            self.stream.write("\n")
            self.stream.flush()


def parallel_map(fn, jobs, label="", weights=None, workers=None):
    """Runs fn(job) for every job across worker processes, showing progress.
    Returns the results in the same order as jobs.

    weights: optional size of each job (e.g. simulations it runs).
    """
    weights = weights or [1] * len(jobs)
    bar = Progress(sum(weights), label)
    results = [None] * len(jobs)
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fn, job): i for i, job in enumerate(jobs)}
            for future in as_completed(futures):
                i = futures[future]
                results[i] = future.result()
                bar.update(weights[i])
    except BaseException:
        bar.close("failed")     # includes Ctrl+C
        raise
    bar.close()
    return results
