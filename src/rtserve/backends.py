"""Policy backends for the server: each maps (state, tactile, images) -> an action chunk [n, 7]."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np


class HoldBackend:
    """Test backend: holds the current joint positions and keeps the gripper as it is."""

    n = 30

    def reset(self):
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

    def reset(self):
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
        return chunk.squeeze(0).float().cpu().numpy()
