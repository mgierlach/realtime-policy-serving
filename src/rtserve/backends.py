"""Policy backends for the server: each maps (state, tactile, images) -> an action chunk [n, 7]."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np


class HoldBackend:
    """Test backend: holds the current joint positions and keeps the gripper as it is."""

    n = 30

    def reset(self, seed=None):
        pass

    def predict(self, state: np.ndarray, tactile: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        a = np.r_[state[:6], 0.3].astype(np.float32)
        return np.repeat(a[None], self.n, axis=0)


class ACTBackend:
    """A touchpolicy ACT checkpoint. Returns the whole chunk (not one action) so the robot can schedule it."""

    def __init__(self, ckpt: str | Path, device: str | None = None):
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.act.processor_act import make_act_pre_post_processors

        self.torch = torch
        ck = Path(ckpt)
        self.meta = json.loads((ck / "train_meta.json").read_text())
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.policy = ACTPolicy.from_pretrained(ck).to(self.device).eval()
        with open(ck / "stats.pkl", "rb") as f:
            stats = pickle.load(f)
        self.pre, self.post = make_act_pre_post_processors(self.policy.config, dataset_stats=stats)
        self.touch = "observation.environment_state" in self.policy.config.input_features
        self.cams = tuple(self.meta["cameras"])
        self.n = self.policy.config.chunk_size

    def reset(self, seed=None):
        self.policy.reset()

    def predict(self, state, tactile, images):
        t = self.torch
        b = {f"observation.images.{c}": t.from_numpy(images[c]).permute(2, 0, 1).float().div(255).unsqueeze(0)
             for c in self.cams}
        b["observation.state"] = t.from_numpy(state).float().unsqueeze(0)
        if self.touch:
            tac = tactile.reshape(2, 3, 4, 3)
            b["observation.environment_state"] = t.from_numpy(
                np.concatenate([tactile, tac[:, 0].sum(axis=(1, 2))])).float().unsqueeze(0)
        with t.no_grad():
            chunk = self.policy.predict_action_chunk(self.pre(b))          # [1, n, 7], normalised
            chunk = self.post(chunk)
        out = chunk.squeeze(0).float().cpu().numpy()
        if self.meta.get("grip_log"):          # touchpolicy trains the gripper channel in log space (see its DECISIONS)
            out[:, 6] = np.exp(out[:, 6])
        return out


class ReplayBackend:
    """Oracle for demos and plumbing tests: serves the privileged scripted expert's trajectory for the episode seed.

    Tracking oracle: every call localises the robot on the expert trajectory (dead-reckoning from the last call,
    corrected by nearest joint state), so it resumes correctly after holds, sync waits and server restarts.
    """

    n = 30

    def __init__(self, split: str = "fragile", progress: str = "time", n_exec: int = 8):
        # progress="time": localise by dead-reckoning + state (async, time-aligned chunks)
        # progress="count": the robot executes exactly n_exec actions per chunk (sync), so advance by n_exec
        self.split, self.seed, self.anchor, self.progress, self.n_exec = split, None, None, progress, n_exec

    def reset(self, seed=None):
        from tacsim.env import TacSimEnv
        from tacsim.expert import ScriptedExpert

        if seed is None or seed == self.seed:
            self.anchor = None
            return
        env = TacSimEnv(cameras=(), split=self.split)
        env.reset(seed=int(seed))
        frames, _ = ScriptedExpert(env, mode="privileged").rollout(record=True)
        self.states = np.stack([f[0]["state"] for f in frames])
        self.actions = np.stack([f[1] for f in frames]).astype(np.float32)
        self.phases = [f[2]["phase"] for f in frames]
        self.seed, self.anchor = seed, None

    def predict(self, state, tactile, images, seq: int = 0):
        d = np.linalg.norm(self.states[:, :6] - state[:6], axis=1)
        if self.anchor is None:                           # fresh episode or fresh server: global localisation
            j = int(np.flatnonzero(d <= d.min() + 1e-3)[0])
        elif self.progress == "count":
            j = min(self.anchor[0] + self.n_exec, len(d) - 1)
        else:
            # dead-reckon from the last anchor, then correct by state inside a window behind it (the robot may have
            # been holding: sync waits, watchdog) with a small pull towards the dead-reckoned index
            pred = self.anchor[0] + (seq - self.anchor[1])
            lo, hi = max(0, pred - 60), min(len(d), pred + 3)
            w = np.arange(lo, hi)
            j = int(w[np.argmin(d[lo:hi] + 1e-3 * np.abs(w - pred))]) if hi > lo else len(d) - 1
        self.anchor = (j, seq)
        idx = np.clip(np.arange(j, j + self.n), 0, len(self.actions) - 1)
        return self.actions[idx]
