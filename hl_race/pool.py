"""Fly many worlds on all cores. Single-threaded workers are about twice as fast as one big batch."""

from __future__ import annotations

import os
from multiprocessing import get_context

import numpy as np

WORKERS = os.cpu_count() or 1
ENV = {"XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
       "OPENBLAS_NUM_THREADS": "1", "SCIPY_ARRAY_API": "1", "JAX_PLATFORMS": "cpu"}
_pool = None


def _work(job):
    from .envs import rollout
    from .policy import RacePolicy
    knots, params, features, level, seeds, noise, steps = job
    return rollout(RacePolicy(knots, params, len(seeds), features), level, seeds, noise, steps)


def run(job, jobs):
    """Map over the shared worker pool, in order."""
    global _pool
    if _pool is None:
        old = {k: os.environ.get(k) for k in ENV}
        os.environ.update(ENV)
        _pool = get_context("spawn").Pool(WORKERS)
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return _pool.map(job, jobs, chunksize=1)


def fly(knots, params, features, level, seeds, noise, steps):
    """World i flies knots[i], params[..][i] on scenario seeds[i]. Returns one merged Batch."""
    n = len(seeds)
    size = -(-n // WORKERS)  # equal chunks (the last one padded) so nothing is recompiled
    take = lambda v, i: np.broadcast_to(v, (n,) + np.shape(v)[1:])[i] if np.ndim(v) else v
    jobs = []
    for c in range(0, n, size):
        i = np.minimum(np.arange(c, c + size), n - 1)
        jobs.append((knots[i], {k: take(v, i) for k, v in params.items()}, features, level,
                     np.asarray(seeds)[i], (noise + c) % (1 << 31), steps))
    parts = run(_work, jobs)
    return type(parts[0])(*(np.concatenate([getattr(p, f) for p in parts])[:n]
                            for f in parts[0].__dataclass_fields__))
