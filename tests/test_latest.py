import threading
import time

from rtserve.server import Latest


def test_latest_keeps_only_newest():
    b = Latest()
    for i in range(5):
        b.put(i)
    item, v = b.get_newer(0, timeout=0.1)
    assert item == 4 and v == 5
    assert b.get_newer(v, timeout=0.01) == (None, v)


def test_latest_wakes_reader():
    b = Latest()
    threading.Timer(0.05, b.put, args=("x",)).start()
    t = time.monotonic()
    item, _ = b.get_newer(0, timeout=1.0)
    assert item == "x" and time.monotonic() - t < 0.5
