"""Camera thread: renders the sim at its own rate from a snapshot of the physics state, like a real camera
device. The control loop never blocks on rendering; it takes the latest frame and knows the frame's age.
"""
from __future__ import annotations

import threading
import time

import mujoco
import numpy as np


class SimCamera:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, cams: tuple[str, ...], size: int, fps: float = 60.0):
        self.m, self.src, self.cams, self.size, self.period = model, data, cams, size, 1.0 / fps
        self.d = mujoco.MjData(model)
        self.lock = threading.Lock()
        self.frames, self.t_capture, self.count = None, 0.0, 0
        self.render_ms: list[float] = []
        self._stop = threading.Event()
        self._snap = threading.Lock()          # the control loop holds this while stepping physics
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        r = mujoco.Renderer(self.m, self.size, self.size)       # GL context lives in this thread
        nxt = time.monotonic()
        while not self._stop.is_set():
            nxt += self.period
            with self._snap:                                      # consistent snapshot of the state
                self.d.qpos[:] = self.src.qpos; self.d.qvel[:] = self.src.qvel
                self.d.mocap_pos[:] = self.src.mocap_pos; self.d.mocap_quat[:] = self.src.mocap_quat
                t_cap = time.monotonic()
            mujoco.mj_forward(self.m, self.d)
            t0 = time.monotonic()
            imgs = []
            for c in self.cams:
                r.update_scene(self.d, camera=c)
                imgs.append(r.render().copy())
            self.render_ms.append(1000 * (time.monotonic() - t0))
            with self.lock:
                self.frames, self.t_capture, self.count = np.stack(imgs), t_cap, self.count + 1
            dt = nxt - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            else:
                nxt = time.monotonic()                            # drop, don't queue
        r.close()

    def latest(self):
        with self.lock:
            return self.frames, self.t_capture, self.count

    def stepping(self):
        """Context manager for the control loop: no snapshot is taken while physics is mid-step."""
        return self._snap

    def close(self):
        self._stop.set(); self.thread.join(timeout=1.0)
