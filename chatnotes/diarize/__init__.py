"""Who spoke when.

    from chatnotes.diarize import Diarizer
    d = Diarizer("~/chatnotes-models", procs=8)
    turns, n = d(x)          # x: 16 kHz mono float32; turns [[start, end, "A"], ...]

profile=True (default): the first pass finds where someone speaks, the profile pass decides who (and how many).
On hand-labelled conversations it moved the speakers' average share heard right from 79 to 92 % (two people),
66 to 97 % (three) and 66 to 82 % (six). profile=False: the first pass alone (sherpa-onnx).
"""
import os
from . import base, profile as _profile


class Diarizer:
    def __init__(self, models_dir, procs=None, threads=4, profile=True):
        self.fp = base.FirstPass(models_dir, threads=threads)
        _profile.configure(self.fp.emb, threads=threads)
        self.use_profile = profile
        procs = procs if procs is not None else max(1, (os.cpu_count() or 2) - 2)
        self.pool = None
        if procs > 1:
            from .parallel import Pool
            self.pool = Pool(models_dir, procs)

    def close(self):
        if self.pool:
            self.pool.close()

    def __call__(self, x, n=-1):
        """[[start, end, label]], number of speakers. n > 0: exactly n speakers (first pass only)"""
        if not self.use_profile or n > 0:
            return self.fp.diarize(x, n)
        if self.pool:
            base_turns = self.pool.first_pass(x, lambda y: self.fp.diarize(y)[0])
            _profile.FEATS = self.pool.feats
        else:
            base_turns = self.fp.diarize(x)[0]
            _profile.FEATS = None
        if not base_turns:
            return [], 0
        turns, k = _profile.diarize(x, base=base_turns)
        return (turns, k) if turns else self.fp.diarize(x, n)
