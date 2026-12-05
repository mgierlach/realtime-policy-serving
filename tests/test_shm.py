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
