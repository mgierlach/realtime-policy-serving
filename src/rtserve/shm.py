"""Shared-memory frame ring between the robot process (writer) and the policy server (reader).

Layout per slot: [seq_begin f64][t_capture f64][seq_end f64] header + cams x H x W x 3 uint8 pixels.
Writer: seq_begin = seq -> pixels -> t_capture -> seq_end = seq. A reader copies the pixels and accepts the frame only
if seq_begin == seq_end == the expected seq (seqlock), so a slot overwritten mid-read is detected, never used torn.
"""
from __future__ import annotations

from multiprocessing import resource_tracker, shared_memory

import numpy as np

HDR = 3


class FrameRing:
    def __init__(self, name: str, n_slots: int, cams: int, size: int, create: bool = False):
        self.n, self.cams, self.size = n_slots, cams, size
        self.px = cams * size * size * 3
        nbytes = n_slots * (HDR * 8 + self.px)
        if create:
            try:                                   # stale segment from a crashed run
                old = shared_memory.SharedMemory(name=name)
                old.close(); old.unlink()
            except FileNotFoundError:
                pass
            self.shm = shared_memory.SharedMemory(name=name, create=True, size=nbytes)
        else:
            self.shm = shared_memory.SharedMemory(name=name)
            # Python < 3.13 registers attached segments with this process's resource tracker, which UNLINKS them when
            # the process dies, so a crashed reader would delete the writer's live ring. Only the creator owns it.
            resource_tracker.unregister(self.shm._name, "shared_memory")
        self.owner = create
        self.hdr = np.ndarray((n_slots, HDR), dtype=np.float64, buffer=self.shm.buf, offset=0)
        self.pix = np.ndarray((n_slots, cams, size, size, 3), dtype=np.uint8, buffer=self.shm.buf,
                              offset=n_slots * HDR * 8)
        if create:
            self.hdr[:] = -1

    def write(self, seq: int, t_capture: float, frames: np.ndarray) -> int:
        k = seq % self.n
        self.hdr[k, 0] = seq
        self.pix[k] = frames
        self.hdr[k, 1] = t_capture
        self.hdr[k, 2] = seq
        return k

    def read(self, slot: int, seq: int) -> tuple[np.ndarray, float] | None:
        if self.hdr[slot, 0] != seq:
            return None
        img = self.pix[slot].copy()
        t = float(self.hdr[slot, 1])
        if self.hdr[slot, 0] != seq or self.hdr[slot, 2] != seq:
            return None                              # overwritten during the copy
        return img, t

    def close(self):
        # drop numpy views before closing the mapping
        del self.hdr, self.pix
        self.shm.close()
        if self.owner:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
