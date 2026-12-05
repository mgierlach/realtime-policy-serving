# realtime-policy-serving (rtserve): decisions log

## Architecture (2026-12-05)
- Two processes: the **robot** (tacsim paced to wall-clock time) and the **policy server** (gRPC). One bidirectional
  stream: observations go out fire-and-forget, action chunks come back. Images go through a **shared-memory ring**
  (stdlib `multiprocessing.shared_memory`). The gRPC message carries only the slot number, the capture time, state and
  tactile data. iceoryx2 is left as a stretch goal: the stdlib ring is enough to show the pattern, and adding a
  native dependency on macOS isn't worth the risk.
- **Latest-wins everywhere** (`Latest` single-slot mailbox). The robot's outbox and the server's inbox both keep only the
  newest message. Under load the server skips observations (counted as `dropped`) instead of working through a backlog
  of stale ones.
- **Seqlock frame ring:** the writer stamps the slot's sequence number before and after writing the pixels. If the
  reader sees a mismatch, the slot was overwritten mid-copy, so the frame is rejected (counted as `torn`), never used.
- The server returns **whole chunks** with the observation sequence number they answer. The robot aligns actions in
  time: action index = current tick − chunk's obs_seq. A chunk that arrives late is therefore executed from its
  middle, not from its first action.

## Chunk execution modes
- `sync`: publish, hold position until that observation's chunk arrives, execute `n_exec`=8 actions, repeat. This is the
  naive baseline: the robot stalls for one round trip on every chunk.
- `async`: publish every tick and always execute the newest time-aligned chunk. Crossfade linearly over 4 ticks when
  a new chunk takes over, so the motion doesn't jump at chunk boundaries.
- Watchdog: if there has been no chunk for 500 ms, **hold the last joint targets and the grip**. The hand never opens
  on a timeout, because releasing a fragile object is worse than pausing.

## Tail-latency hunt #1: backlog after overruns (fixed)
- Symptom: the first end-to-end run had 85 of 90 ticks overrun and p99 lateness of **2.4 s**.
- Cause: the scheduler used fixed targets (t0 + k·period). After a few slow ticks every later tick is "late", and
  the loop tries to catch up by running back to back, so lateness never recovers.
- Fix: **drop, don't queue**. If a tick starts more than one period late, re-anchor the schedule and count the skipped
  ticks (`missed`). p99 lateness went to 31 ms with rendering still in the loop.

## Tail-latency hunt #2: rendering inside the control tick (fixed)
- Symptom: tick p50 27 ms and p99 **213 ms** at 30 Hz, so overruns remained even after fix #1.
- Profile: tacsim step with 2 cameras at 128 px took **61 ms**; physics alone took **5.6 ms**. Rendering was over 90% of the tick.
- Fix: a **camera thread** (`camera.py`) renders at its own 60 fps from a locked snapshot of qpos/qvel, like a real
  camera device. The control loop only takes the latest frame and records its real capture time (`frame_age`).
- Result (30 Hz, 50 ms injected server latency, CPU shared with 4 background jobs):

| metric | before | after |
|---|---|---|
| overruns in 90 ticks | 24 (64 ticks missed) | **0** |
| tick lateness, p99 | 30.5 ms | **4 ms** |
| physics step, p99 | 213 ms | **3–5 ms** |
| frame age, p50 | n/a (rendered in-tick) | 35 ms |

- Trade-off: the policy now sees a frame that is up to one camera period plus render time old (as on real hardware),
  and `frame_age` makes that cost visible instead of hiding it inside the tick.

## First sync vs async reading (hold backend, 50 ms injected latency)
- Action age, i.e. time from frame capture to the moment its action is executed:

| mode | p50 | p99 | ticks spent holding |
|---|---|---|---|
| async | **141 ms** | 207 ms | 0% |
| sync | 222 ms | 370 ms | 20% |

- The full success-vs-latency experiment needs the trained ACT policy (A2), and is pending.
