"""Real-time 'robot' process: tacsim paced to wall-clock time, talking to the policy server over gRPC.

Action-chunk execution modes
  sync:  publish an observation, hold position until its chunk arrives, then execute the first `n_exec` actions.
  async: publish every tick. Always execute the newest chunk, time-aligned (action index = now_seq - chunk.obs_seq),
         with a linear crossfade over `blend` ticks when a newer chunk replaces the old one. If the newest chunk is
         exhausted, hold (counted as stale).
         Options for chunked learned policies (2026-12-06; "newest chunk wins" at low latency re-plans every tick,
         which made ACT fail to grasp, see DECISIONS):
           min_exec=N  keep executing the current chunk for at least N ticks before switching to a newer one
           ensemble=m  ACT-style temporal ensembling on the robot: average every live chunk's action for this tick,
                       weight exp(-m*i) with i=0 for the oldest chunk (ACT's convention); crossfade unused
Watchdog: if no chunk has arrived for `watchdog_ms`, hold the last joint targets and grip (never open the hand),
and keep publishing until the policy comes back.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field

import grpc
import numpy as np
from tacsim.env import TacSimEnv

from .camera import SimCamera
from .pb import policy_pb2 as pb
from .pb import policy_pb2_grpc as pbg
from .server import Latest
from .shm import FrameRing


@dataclass
class Chunk:
    obs_seq: int
    episode: int
    actions: np.ndarray
    t_arrive: float
    infer_ms: float
    rtt_ms: float          # arrival - capture time of the observation it answers


@dataclass
class TickLog:
    late_ms: list = field(default_factory=list)
    action_age_ms: list = field(default_factory=list)   # now - capture time of the obs behind the executed action
    infer_ms: list = field(default_factory=list)
    rtt_ms: list = field(default_factory=list)
    stale: int = 0
    held: int = 0
    watchdog: int = 0
    overruns: int = 0           # ticks that started more than one period late
    missed: int = 0             # ticks skipped by re-anchoring (never executed)
    ticks: int = 0
    step_ms: list = field(default_factory=list)       # physics + rendering of one tick
    publish_ms: list = field(default_factory=list)    # shm write + message build
    trace: list = field(default_factory=list)         # per tick: t, connected, held, watchdog, grip force, object z
    actions: list = field(default_factory=list)       # executed actions (for smoothness)
    warmup_ms: float = 0.0


class Robot:
    def __init__(self, addr: str = "127.0.0.1:50051", hz: float = 30.0, mode: str = "async", n_exec: int = 8,
                 blend: int = 4, cams=("front", "wrist"), size: int = 128, split: str = "fragile",
                 ring: str = "rtserve_frames", ring_slots: int = 8, watchdog_ms: float = 500.0,
                 health_path: str | None = None, tactile_noise: dict | None = None, camera_fps: float = 60.0,
                 failsafe: str = "hold", max_steps: int = 600, min_exec: int = 1, ensemble: float | None = None):
        self.addr, self.period, self.mode, self.n_exec, self.blend = addr, 1.0 / hz, mode, n_exec, blend
        self.cams, self.watchdog, self.failsafe = tuple(cams), watchdog_ms / 1000, failsafe
        self.min_exec, self.ensemble = max(1, int(min_exec)), ensemble
        # physics without rendering; cameras run in their own thread at camera_fps (see camera.py)
        # generous step budget: slowness (sync waits, watchdog holds) is reported as duration, not as a timeout
        self.env = TacSimEnv(cameras=(), split=split, tactile_noise=tactile_noise, max_steps=max_steps)
        self.camera = SimCamera(self.env.m, self.env.d, self.cams, size, fps=camera_fps)
        self.ring = FrameRing(ring, ring_slots, len(self.cams), size, create=True)
        self.outbox, self.chunks = Latest(), Latest()
        self.health_path, self.episode, self.seed = health_path, 0, 0
        self.connected, self._stop = False, threading.Event()
        self._t_capture = {}
        self.frame_age_ms: list[float] = []
        self.on_tick = None                 # optional callback(k, info), e.g. for fault injection
        threading.Thread(target=self._link, daemon=True).start()

    # ------------------------------------------------------------- transport (with reconnect)
    def _requests(self):
        seen = 0
        while not self._stop.is_set():
            item, seen = self.outbox.get_newer(seen, timeout=0.2)
            if item is not None:
                yield item

    def _link(self):
        backoff = 0.1
        while not self._stop.is_set():
            try:
                ch = grpc.insecure_channel(self.addr, options=[("grpc.keepalive_time_ms", 2000),
                                                               ("grpc.keepalive_timeout_ms", 1000)])
                grpc.channel_ready_future(ch).result(timeout=2.0)
                self.connected, backoff = True, 0.1
                for r in pbg.PolicyStub(ch).Stream(self._requests()):
                    now = time.monotonic()
                    acts = np.frombuffer(r.actions, np.float32).reshape(r.n, r.dim)
                    tc = self._t_capture.get((r.episode, r.obs_seq), now)
                    self.chunks.put(Chunk(r.obs_seq, r.episode, acts, now, 1000 * (r.t_infer_end - r.t_infer_start),
                                          1000 * (now - tc)))
            except (grpc.RpcError, grpc.FutureTimeoutError):
                pass
            self.connected = False
            time.sleep(backoff); backoff = min(2.0, backoff * 2)

    def _publish(self, seq: int, obs: dict, t_capture: float, reset: bool = False):
        frames, t_capture, _ = self.camera.latest()          # newest camera frame and its real capture time
        slot = self.ring.write(seq, t_capture, frames)
        self._t_capture[(self.episode, seq)] = t_capture
        self.frame_age_ms.append(1000 * (time.monotonic() - t_capture))
        self.outbox.put(pb.Observation(seq=seq, episode=self.episode, t_capture=t_capture,
                                       state=obs["state"].tobytes(), tactile=obs["tactile"].reshape(-1).tobytes(),
                                       frame_slot=slot, reset=reset, seed=self.seed))

    # ------------------------------------------------------------- control loop
    def run_episode(self, seed: int, max_ticks: int = 600, warmup_timeout: float = 60.0) -> tuple[dict, TickLog]:
        self.episode += 1
        self.seed = seed
        self._t_capture = {}
        with self.camera.stepping():
            obs, info = self.env.reset(seed=seed)
        n0 = self.camera.latest()[2]
        while self.camera.latest()[2] < n0 + 2:          # wait for frames of the new scene
            time.sleep(0.005)
        hold = np.r_[self.env.home, 1.0].astype(np.float32)
        hold[6] = 0.3
        log = TickLog()
        # warm-up handshake: send the reset observation and wait (clock not started) until the policy has answered
        # once, so model loading / first-call compilation never happens inside the real-time loop
        seen = self.chunks.version
        tw = time.monotonic()
        self._publish(0, obs, tw, reset=True)
        first = None
        while time.monotonic() - tw < warmup_timeout:
            item, seen = self.chunks.get_newer(seen, timeout=0.2)
            if item is not None and item.episode == self.episode:
                first = item
                break
        log.warmup_ms = 1000 * (time.monotonic() - tw)
        cur, prev, switch_k, pending = first, None, -10**9, None
        live = [first] if first is not None else []          # chunks for temporal ensembling, oldest first
        if first is not None:
            self._t_capture[(self.episode, 0)] = time.monotonic()   # warm-up wait is not action age
        sync_req, sync_start, last_chunk_t = (0 if first is not None else None), None, time.monotonic()
        t0 = time.monotonic()
        for k in range(max_ticks):
            target = t0 + k * self.period
            while (dt := target - time.monotonic()) > 0.002:
                time.sleep(dt - 0.0015)
            while time.monotonic() < target:
                pass
            now = time.monotonic()
            late = now - target
            if late > self.period:
                # drop, don't queue: re-anchor the schedule so lateness can't accumulate into a backlog
                missed = int(late / self.period)
                t0 += missed * self.period
                log.overruns += 1; log.missed += missed
                late -= missed * self.period
            log.late_ms.append(1000 * late); log.ticks += 1
            t_capture = now                                   # superseded by the camera frame time in _publish
            # newest chunk for this episode
            item, seen = self.chunks.get_newer(seen, timeout=0.0)
            if item is not None and item.episode == self.episode:
                last_chunk_t = item.t_arrive
                log.infer_ms.append(item.infer_ms); log.rtt_ms.append(item.rtt_ms)
                pending = item
                if self.ensemble is not None:
                    live.append(item)
            if pending is not None:
                exhausted = cur is None or not (0 <= k - cur.obs_seq < len(cur.actions))
                if self.mode != "async" or k - switch_k >= self.min_exec or exhausted:
                    prev, cur, switch_k, pending = cur, pending, k, None
            tp = time.monotonic()
            if self.mode == "async":
                if k > 0:
                    self._publish(k, obs, t_capture)
                a = None
                if self.ensemble is not None:
                    live = [c for c in live if k - c.obs_seq < len(c.actions)]
                    acts = [(c.actions[k - c.obs_seq], c) for c in live if 0 <= k - c.obs_seq]
                    if acts:
                        w = np.exp(-self.ensemble * np.arange(len(acts)))
                        a = (np.stack([x for x, _ in acts]) * w[:, None]).sum(0) / w.sum()
                        newest = acts[-1][1]
                        log.action_age_ms.append(1000 * (now - self._t_capture.get((self.episode, newest.obs_seq), now)))
                    else:
                        log.stale += 1
                elif cur is not None:
                    i = k - cur.obs_seq
                    if 0 <= i < len(cur.actions):
                        a = cur.actions[i]
                        if prev is not None and k - switch_k < self.blend:
                            j = k - prev.obs_seq
                            if 0 <= j < len(prev.actions):
                                w = (k - switch_k + 1) / (self.blend + 1)
                                a = a + (1 - w) * (prev.actions[j] - a)   # bit-exact when the chunks agree
                        log.action_age_ms.append(1000 * (now - self._t_capture.get((self.episode, cur.obs_seq), now)))
                    else:
                        log.stale += 1
            else:  # sync
                a = None
                if sync_req is None:
                    sync_req = k
                    if k > 0:
                        self._publish(k, obs, t_capture)
                if cur is not None and cur.obs_seq == sync_req:
                    if sync_start is None:
                        sync_start = k
                    i = k - sync_start
                    if i < min(self.n_exec, len(cur.actions)):
                        a = cur.actions[i]
                        log.action_age_ms.append(1000 * (now - self._t_capture.get((self.episode, cur.obs_seq), now)))
                    if i + 1 >= min(self.n_exec, len(cur.actions)):
                        sync_req, sync_start = None, None   # request the next chunk on the next tick
            log.publish_ms.append(1000 * (time.monotonic() - tp))
            was_held = a is None
            if a is None:
                a = hold; log.held += 1
                wd = now - last_chunk_t > self.watchdog
                if wd:
                    log.watchdog += 1                        # policy silent: hold joints and grip, never release
                    if self.failsafe == "release":           # naive failsafe, for contrast only: open the hand
                        a = hold.copy(); a[5], a[6] = 1.2, 1.0
            else:
                hold = np.array(a, dtype=np.float32)
            log.actions.append(np.array(a, dtype=np.float32))
            ts = time.monotonic()
            with self.camera.stepping():
                obs, _, term, trunc, info = self.env.step(a)
            log.step_ms.append(1000 * (time.monotonic() - ts))
            log.trace.append((now - t0, self.connected, was_held, now - last_chunk_t > self.watchdog,
                              float(info["grip_force"]), float(info["object_pos"][2])))
            if self.on_tick is not None:
                self.on_tick(k, info)
            if term or trunc:
                break
        return info, log

    def health(self, log: TickLog) -> dict:
        p = lambda x, q: float(np.percentile(x, q)) if len(x) else float("nan")
        h = dict(t=time.time(), connected=self.connected, ticks=log.ticks, overruns=log.overruns, missed=log.missed,
                 frame_age_p50_ms=p(self.frame_age_ms, 50), frame_age_p99_ms=p(self.frame_age_ms, 99),
                 render_p50_ms=p(self.camera.render_ms, 50),
                 step_p50_ms=p(log.step_ms, 50), step_p99_ms=p(log.step_ms, 99), publish_p99_ms=p(log.publish_ms, 99),
                 late_p99_ms=p(log.late_ms, 99), action_age_p50_ms=p(log.action_age_ms, 50),
                 action_age_p99_ms=p(log.action_age_ms, 99), infer_p50_ms=p(log.infer_ms, 50),
                 infer_p99_ms=p(log.infer_ms, 99), rtt_p50_ms=p(log.rtt_ms, 50), rtt_p99_ms=p(log.rtt_ms, 99),
                 stale_frac=log.stale / max(log.ticks, 1), held_frac=log.held / max(log.ticks, 1),
                 watchdog_ticks=log.watchdog)
        if self.health_path:
            with open(self.health_path, "a") as f:
                f.write(json.dumps(h) + "\n")
        return h

    def close(self):
        self._stop.set(); self.outbox.close()
        self.camera.close()
        self.ring.close()
