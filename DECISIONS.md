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

## Robustness bug: a crashed reader deleted the writer's shared memory (fixed, 2026-12-05)
- Symptom: in the crash demo the restarted server never served again. The robot's watchdog held the grip correctly,
  but only until the episode timed out.
- Cause: Python < 3.13 registers *attached* `SharedMemory` segments with the attaching process's resource tracker.
  When the server process was SIGKILLed, its tracker **unlinked the robot's live frame ring**, so the restarted server
  couldn't attach.
- Fix: the reader unregisters the segment from its tracker, so only the creator (the robot) owns it.
  Regression test `tests/test_shm.py::test_reader_process_crash_does_not_unlink_ring` runs the reader in a separate
  interpreter, because a `multiprocessing` child shares the parent's tracker and would not reproduce the bug. The test
  fails without the fix.
- Second bug found by the same demo: the trace's "held" flag used `a is hold`, but `np.asarray(a)` returns the same
  object, so it was always true. It's now an explicit flag.

## Crash demo, first pass (replay oracle backend, 5 seeds; NOT final)
- `scripts/crash_demo.py`: SIGKILL the supervised server 0.4 s after lift-off.

| arm | outcomes | mean server restart | mean longest hold |
|---|---|---|---|
| no fault | 4 success, 1 timeout | n/a | 0.88 s |
| kill + hold | **5/5 success** | **0.62 s** | 1.46 s |
| kill + release | 4 success, 1 dropped | 13.1 s (outlier) | 2.0 s |

- Open questions to check before using these numbers:
  1. Why does "release" mostly still succeed? The kill timing (0.4 s after lift) probably lands during lowering, or the
     open-hand command arrives after placement. Kill on a carry-phase tick instead.
  2. Why did one no-fault episode time out? The start-up hold (the server computes the expert rollout at reset, so
     the watchdog fires about 11 ticks) shifts the trajectory, so the oracle should be warmed before the episode starts.
  3. Where does the 13 s restart outlier come from? Possibly the CPU is contended by the 4 background jobs. Log the spawn-to-ready time.

## Quiet-machine reruns (2026-12-06)
- ACT backend now decodes the log-space gripper channel when `train_meta.json` has `grip_log` (touchpolicy's fix).
- Running the ACT backend: lerobot lives in the contact-rich-manipulation venv, which pins protobuf 6.33, while this
  repo's stubs were generated for protobuf 7 (the runtime refuses older versions). Not changing either environment:
  the ACT sweep runs under the sim venv with `PYTHONPATH` pointing at a copy of `rtserve` whose stubs were regenerated
  with grpcio-tools 1.75.1 (protobuf 6.31 gencode). The wire format is the same; only the Python glue differs.
  Production fix: one pinned protobuf across both, or the policy server in its own venv (it is already a separate process).
- Serving runs ACT chunks with the robot's own async crossfade, not ACT temporal ensembling (touchpolicy's eval mode),
  so absolute ACT success here is not comparable to section 6 of the report. What's measured is the latency effect.

## Fix: chunk switching for learned chunked policies (2026-12-06)
- Problem (quiet-machine sweep): with a fast server, async "newest chunk wins" re-plans every tick, and ACT failed to
  grasp in 24/30 episodes at 0 ms. This matches touchpolicy's offline "replan every step" (100% not grasped).
- Two robot-side options (`Robot(min_exec=..., ensemble=...)`, `latency_sweep.py --min_exec/--ensemble`). The defaults
  keep the old behaviour exactly.
  - `min_exec=N`: a newer chunk waits until the current one has run N ticks (or is exhausted). It is still
    time-aligned when it takes over, and the 4-tick crossfade still applies.
  - `ensemble=m`: every live chunk that covers this tick contributes, weighted exp(-m·i) with i=0 for the oldest
    (ACT's convention). Stale chunks drop out when they run past their end.
- ACT vision_touch, async, 30 seeds:
  | switching | 0 ms not grasped | 0 ms jerk | 0 ms duration | success 0/100/300 ms |
  |---|---|---|---|---|
  | newest wins | 24/30 | 0.0099 | 17.7 s | 0 / 13 / 10% |
  | min_exec 8 | 5/30 | 0.0026 | 6.9 s | 10 / 10 / 13% |
  | ensemble 0.01 | 0/30 | 0.0016 | 5.0 s | 10 / 10 / 17% |
- Replay oracle, 20 seeds, 0 and 300 ms: 17 success / 2 crushed / 1 timeout with either option, identical to before.
  So no regression when chunks agree.
- Success stays at the policy's offline level (crushing; touchpolicy A2). The serving layer can stop a policy being
  broken by its loop, but it can't make the policy better than it is offline.
- Recommendation for deployment: robot-side ensembling for ACT-style policies (smoothest, no not-grasped);
  `min_exec` ≈ the training `n_action_steps` for policies trained without ensembling.
