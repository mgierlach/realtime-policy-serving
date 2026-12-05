"""gRPC policy server: latest-observation-wins inference, action chunks streamed back.

usage: python -m rtserve.server --backend act --ckpt <touchpolicy run dir> --port 50051 [--latency_ms 100]
"""
from __future__ import annotations

import argparse
import threading
import time
from concurrent import futures

import grpc
import numpy as np

from .backends import ACTBackend, HoldBackend, ReplayBackend
from .pb import policy_pb2 as pb
from .pb import policy_pb2_grpc as pbg
from .shm import FrameRing


class Latest:
    """Single-slot mailbox: writers overwrite, the reader waits for something newer than what it has seen."""

    def __init__(self):
        self.cv, self.item, self.version, self.closed = threading.Condition(), None, 0, False

    def put(self, item):
        with self.cv:
            self.item, self.version = item, self.version + 1
            self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()

    def get_newer(self, seen: int, timeout: float = 1.0):
        with self.cv:
            self.cv.wait_for(lambda: self.version > seen or self.closed, timeout)
            return (self.item, self.version) if self.version > seen else (None, seen)


class PolicyService(pbg.PolicyServicer):
    def __init__(self, backend, ring_name: str, ring_slots: int, cams: tuple[str, ...], size: int,
                 latency_ms: float = 0.0, jitter_ms: float = 0.0):
        self.backend, self.cams, self.size = backend, cams, size
        self.ring_args = (ring_name, ring_slots, len(cams), size)
        self.ring = None
        self.latency, self.jitter = latency_ms / 1000, jitter_ms / 1000
        self.rng = np.random.default_rng(0)
        self.stats = dict(dropped=0, served=0, torn=0)

    def _ring(self):
        if self.ring is None:
            self.ring = FrameRing(*self.ring_args, create=False)
        return self.ring

    def Stream(self, request_iterator, context):
        box = Latest()

        def reader():
            last = None
            try:
                for obs in request_iterator:  # ends with RpcError when the robot disconnects
                    if last is not None and obs.seq > last + 1 and not obs.reset:
                        self.stats["dropped"] += obs.seq - last - 1       # robot-side latest semantics
                    last = obs.seq
                    box.put((time.monotonic(), obs))
            except grpc.RpcError:
                pass                                 # client cancelled: normal on robot shutdown or restart
            finally:
                box.close()

        threading.Thread(target=reader, daemon=True).start()
        seen, episode = 0, None
        while context.is_active():
            item, seen = box.get_newer(seen)
            if item is None:
                if box.closed:
                    return
                continue
            t_recv, obs = item
            if obs.reset or obs.episode != episode:
                self.backend.reset(seed=obs.seed); episode = obs.episode
                if self.ring is not None:          # the robot may have restarted and recreated the segment
                    self.ring.close(); self.ring = None
            got = self._ring().read(obs.frame_slot, obs.seq)
            if got is None:
                self.stats["torn"] += 1
                continue
            frames, _ = got
            images = {c: frames[i] for i, c in enumerate(self.cams)}
            t0 = time.monotonic()
            kw = {"seq": obs.seq} if isinstance(self.backend, ReplayBackend) else {}
            chunk = self.backend.predict(np.frombuffer(obs.state, np.float32), np.frombuffer(obs.tactile, np.float32),
                                         images, **kw)
            t1 = time.monotonic()
            delay = self.latency + (self.rng.uniform(0, self.jitter) if self.jitter else 0.0)
            if delay > 0:
                time.sleep(delay)                     # injected latency (slow model / network)
            self.stats["served"] += 1
            yield pb.ActionChunk(obs_seq=obs.seq, episode=obs.episode, t_recv=t_recv, t_infer_start=t0,
                                 t_infer_end=t1, n=chunk.shape[0], dim=chunk.shape[1],
                                 actions=chunk.astype(np.float32).tobytes())


def serve(backend, port: int, ring_name: str, ring_slots: int, cams, size, latency_ms=0.0, jitter_ms=0.0):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=[
        ("grpc.keepalive_time_ms", 2000), ("grpc.keepalive_timeout_ms", 1000),
        ("grpc.keepalive_permit_without_calls", 1), ("grpc.http2.min_ping_interval_without_data_ms", 1000)])
    svc = PolicyService(backend, ring_name, ring_slots, cams, size, latency_ms, jitter_ms)
    pbg.add_PolicyServicer_to_server(svc, server)
    server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    return server, svc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hold", "act", "replay"], default="hold")
    ap.add_argument("--split", default="fragile")
    ap.add_argument("--progress", choices=["time", "count"], default="time", help="replay oracle only")
    ap.add_argument("--n_exec", type=int, default=8, help="replay oracle only")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--ring", default="rtserve_frames")
    ap.add_argument("--ring_slots", type=int, default=8)
    ap.add_argument("--cams", nargs="+", default=["front", "wrist"])
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--latency_ms", type=float, default=0.0)
    ap.add_argument("--jitter_ms", type=float, default=0.0)
    a = ap.parse_args()
    backend = {"act": lambda: ACTBackend(a.ckpt), "hold": HoldBackend,
               "replay": lambda: ReplayBackend(split=a.split, progress=a.progress, n_exec=a.n_exec)}[a.backend]()
    server, _ = serve(backend, a.port, a.ring, a.ring_slots, tuple(a.cams), a.size, a.latency_ms, a.jitter_ms)
    print(f"policy server ({a.backend}) on :{a.port}, injected latency {a.latency_ms} ms", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
