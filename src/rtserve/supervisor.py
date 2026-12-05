"""Process supervisor: keeps the policy server alive, restarting it with backoff, and logs every event.

usage (standalone): python -m rtserve.supervisor -- --backend act --ckpt <dir> --port 50051
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time


class Supervisor:
    def __init__(self, server_args: list[str], log_path: str | None = None, max_backoff: float = 2.0,
                 restart_delay: float | None = None):
        self.args = [sys.executable, "-m", "rtserve.server", *server_args]
        self.log_path, self.max_backoff = log_path, max_backoff
        self.restart_delay = restart_delay        # fixed delay (experiments); None = exponential backoff
        self.proc: subprocess.Popen | None = None
        self.events: list[dict] = []
        self.restarts = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _event(self, kind: str, **kw):
        e = {"t": time.monotonic(), "event": kind, **kw}
        self.events.append(e)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(e) + "\n")

    def _spawn(self):
        self.proc = subprocess.Popen(self.args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._event("spawn", pid=self.proc.pid)
        # readiness: the server prints one line once it is listening
        line = self.proc.stdout.readline()
        if line:
            self._event("ready", pid=self.proc.pid)

    def _run(self):
        backoff = 0.05
        while not self._stop.is_set():
            self._spawn()
            t_start = time.monotonic()
            code = self.proc.wait()
            if self._stop.is_set():
                break
            self._event("exit", code=code)
            if time.monotonic() - t_start > 10:
                backoff = 0.05                     # it had been healthy: restart immediately
            if self.restart_delay is not None:
                time.sleep(self.restart_delay)
            else:
                time.sleep(backoff)
                backoff = min(self.max_backoff, backoff * 2)
            self.restarts += 1

    def start(self):
        self._thread.start()
        return self

    def kill(self):
        """Fault injection: SIGKILL the current server process (no cleanup, like a segfault or OOM)."""
        if self.proc and self.proc.poll() is None:
            self._event("inject_kill", pid=self.proc.pid)
            self.proc.kill()

    def stop(self):
        self._stop.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def main():
    args = sys.argv[1:]
    if args and args[0] == "--":
        args = args[1:]
    sup = Supervisor(args, log_path="supervisor.jsonl").start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        sup.stop()


if __name__ == "__main__":
    main()
