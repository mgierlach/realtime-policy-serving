import subprocess
import sys
import time

import numpy as np

from rtserve.shm import FrameRing


def test_ring_roundtrip_and_overwrite_detection():
    w = FrameRing("rt_pytest", 4, 2, 8, create=True)
    r = FrameRing("rt_pytest", 4, 2, 8, create=False)
    f = np.random.default_rng(0).integers(0, 255, (2, 8, 8, 3), dtype=np.uint8)
    slot = w.write(5, 1.25, f)
    img, t = r.read(slot, 5)
    assert t == 1.25 and np.array_equal(img, f)
    w.write(9, 2.0, f)                    # same slot (9 % 4 == 5 % 4): seq 5 is gone
    assert r.read(slot, 5) is None
    r.close(); w.close()


def test_reader_process_crash_does_not_unlink_ring():
    w = FrameRing("rt_pytest_crash", 2, 1, 4, create=True)
    # a separate interpreter, like the policy server: it has its own resource tracker
    code = ("import os, signal; from rtserve.shm import FrameRing; "
            "FrameRing('rt_pytest_crash', 2, 1, 4, create=False); os.kill(os.getpid(), signal.SIGKILL)")
    subprocess.run([sys.executable, "-c", code], check=False)
    time.sleep(0.5)                        # give the child's resource tracker time to clean up
    r = FrameRing("rt_pytest_crash", 2, 1, 4, create=False)   # must still exist
    r.close(); w.close()
