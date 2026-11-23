"""Diarization over a pool of processes. The work is many short spans one after another, so more threads per process
barely help (a 12-minute recording: 163 s on 4 threads, 156 s on 8); spreading the spans over processes does
(47 s on 8 processes, same result):

  first pass   the recording cut into one piece per process (>= PIECE_MIN_S long) at its quietest 0.1 s near each
               mark; each piece diarized on its own. Only WHERE someone speaks is used from it -- the profile pass
               names the speakers -- so the pieces' own labels are never compared.
  profile      the embedding + delivery features of the profile pass's spans, in contiguous batches.

Processes are started with "spawn" (forking a process that already runs onnxruntime threads is not safe) and keep
their models loaded between recordings.
"""
import multiprocessing as mp
import numpy as np

SR = 16000
PIECE_MIN_S = 60
_W = {}                                            # in each worker process: its own models


def _init(models_dir):
    from . import base, profile
    _W["fp"] = base.FirstPass(models_dir, threads=1)
    profile.configure(_W["fp"].emb, threads=1)


def _feats(job):
    from . import profile
    off, seg, spans, min_emb = job
    out = []
    for a, b in spans:
        s = seg[int((a - off) * SR):int((b - off) * SR)]
        out.append((profile.embed(s) if b - a >= min_emb else None, profile.delivery(s)))
    return out


def _piece(job):
    off, seg = job
    return [(round(s + off, 2), round(e + off, 2), k) for s, e, k in _W["fp"].raw(seg)]


class Pool:
    def __init__(self, models_dir, procs):
        self.procs = procs
        self.pool = mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(models_dir,))

    def close(self):
        self.pool.close(); self.pool.join()

    def feats(self, x, spans, min_emb):
        from . import profile
        if len(spans) < 50:
            return profile.feats_local(x, spans, min_emb)
        nb = self.procs * 3
        size = (len(spans) + nb - 1) // nb
        jobs = []
        for i in range(0, len(spans), size):
            batch = spans[i:i + size]
            a = max(0.0, min(s for s, _ in batch)); b = max(e for _, e in batch)
            jobs.append((a, x[int(a * SR):int(b * SR) + 1], batch, min_emb))
        return [r for part in self.pool.map(_feats, jobs) for r in part]

    def first_pass(self, x, fallback):
        """where someone speaks: [[start, end, label]]; `fallback(x)` (the single-process first pass) when the
        recording is too short to split"""
        from .base import merge
        dur = len(x) / SR
        if dur < 2 * PIECE_MIN_S:
            return fallback(x)
        piece_s = max(PIECE_MIN_S, dur / self.procs)
        fr = SR // 10
        n = len(x) // fr
        e = np.sqrt((x[:n * fr].reshape(n, fr) ** 2).mean(1))
        cuts, t = [0], piece_s
        while t < dur - piece_s / 2:
            lo, hi = int((t - 10) * 10), int((t + 10) * 10)
            cuts.append((lo + int(np.argmin(e[lo:hi]))) * fr)
            t += piece_s
        cuts.append(len(x))
        out = []
        for i, turns in enumerate(self.pool.map(_piece, [(a / SR, x[a:b]) for a, b in zip(cuts, cuts[1:])])):
            out += merge([(s, e_, f"{i}_{k}") for s, e_, k in turns])
        return [[s, e_, k] for s, e_, k in sorted(out)]
