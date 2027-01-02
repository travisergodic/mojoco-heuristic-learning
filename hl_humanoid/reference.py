"""Published neural-network policies, for comparison and measurement only.

Nothing here is used by the heuristic policies at run time. Weights are not part of this repository;
put a Stable-Baselines3 archive at $HL_REFERENCE/NAME/m.zip and use the policy name "nn:NAME".
Archives are third-party pickles, so only plain number arrays are accepted: anything else in the
file is refused rather than executed.
"""

from __future__ import annotations

import io
import os
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64}


def _tensor(storage, offset, size, stride, *_):
    step = storage.itemsize
    return np.lib.stride_tricks.as_strided(storage[offset:], size, [s * step for s in stride]).copy()


class _Arrays(pickle.Unpickler):
    ALLOWED = {("torch._utils", "_rebuild_tensor_v2"): _tensor, ("collections", "OrderedDict"): OrderedDict}

    def __init__(self, archive: zipfile.ZipFile):
        root = next(n for n in archive.namelist() if n.endswith("data.pkl")).removesuffix("data.pkl")
        super().__init__(io.BytesIO(archive.read(root + "data.pkl")))
        self.archive, self.root = archive, root

    def find_class(self, module, name):
        if module == "torch" and name in DTYPES:
            return DTYPES[name]
        if (module, name) in self.ALLOWED:
            return self.ALLOWED[module, name]
        raise pickle.UnpicklingError(f"refused: {module}.{name}")

    def persistent_load(self, pid):
        _, dtype, key, *_ = pid
        return np.frombuffer(self.archive.read(f"{self.root}data/{key}"), dtype)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(path) as outer, zipfile.ZipFile(io.BytesIO(outer.read("policy.pth"))) as inner:
        return dict(_Arrays(inner).load())


def old_observation(data) -> np.ndarray:
    """The 376 numbers of Humanoid-v3/v4. Contact forces were always zero there (MuJoCo >= 2.0)."""
    return np.concatenate([data.qpos[2:], data.qvel, data.cinert.ravel(), data.cvel.ravel(),
                           data.qfrc_actuator, np.zeros(84)])


class Network:
    """Deterministic actor of an SB3 SAC, TQC or TD3 archive."""

    def __init__(self, name: str):
        p = load_arrays(Path(os.environ["HL_REFERENCE"]) / name / "m.zip")
        part = "actor.latent_pi" if "actor.mu.weight" in p else "actor.mu"
        ids = sorted({int(k.split(".")[2]) for k in p if k.startswith(part + ".")})
        self.layers = [(p[f"{part}.{i}.weight"], p[f"{part}.{i}.bias"]) for i in ids]
        if part != "actor.mu":
            self.layers.append((p["actor.mu.weight"], p["actor.mu.bias"]))
        self.inputs = self.layers[0][0].shape[1]

    def reset(self):
        pass

    def act_obs(self, obs: np.ndarray, env) -> np.ndarray:
        x = obs if self.inputs == len(obs) else np.r_[obs[:45], old_observation(env.unwrapped.data)[45:]]
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0)
        return 0.4 * np.tanh(x)
