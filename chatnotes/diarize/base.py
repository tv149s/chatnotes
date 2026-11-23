"""The first pass: sherpa-onnx speaker diarization (pyannote segmentation-3.0 + a speaker embedding model, fast
clustering). Used for WHERE someone speaks; the profile pass (profile.py) then decides WHO."""
import os
import numpy as np
import sherpa_onnx as so

SR = 16000
SEG_MODEL = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
EMB_MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"


def model_paths(models_dir):
    d = os.path.expanduser(models_dir)
    seg, emb = os.path.join(d, SEG_MODEL), os.path.join(d, EMB_MODEL)
    for p in (seg, emb):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}: run scripts/download_models.sh {models_dir}")
    return seg, emb


class FirstPass:
    def __init__(self, models_dir, threads=4, threshold=1.0, min_share=0.04, min_s=10.0):
        self.seg, self.emb = model_paths(models_dir)
        self.threads, self.threshold = threads, threshold
        self.min_share, self.min_s = min_share, min_s   # a real speaker has >= 4 % of the speech or >= 10 s of it
        self.sd = self._sd(-1)
        self.ex = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=self.emb, num_threads=threads))

    def _sd(self, n):
        return so.OfflineSpeakerDiarization(so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=self.seg), num_threads=self.threads),
            embedding=so.SpeakerEmbeddingExtractorConfig(model=self.emb, num_threads=self.threads),
            clustering=so.FastClusteringConfig(num_clusters=n, threshold=self.threshold),
            min_duration_on=0.3, min_duration_off=0.5))

    def raw(self, x):
        """[(start, end, speaker)] straight from sherpa-onnx"""
        return [(round(r.start, 2), round(r.end, 2), r.speaker) for r in self.sd.process(x).sort_by_start_time()]

    def diarize(self, x, n=-1):
        """[[start, end, "A"], ...], number of speakers. n > 0: exactly n speakers"""
        sd = self.sd if n <= 0 else self._sd(n)
        turns = [(round(r.start, 2), round(r.end, 2), r.speaker) for r in sd.process(x).sort_by_start_time()]
        if not turns:
            return [], 0
        if n <= 0:
            turns = self.fold_small(x, turns)
        turns = merge(turns)
        names = {}
        for _, _, k in turns:                       # A, B, C ... in order of first appearance
            names.setdefault(k, chr(ord("A") + len(names)) if len(names) < 26 else f"S{len(names) + 1}")
        return [[s, e, names[k]] for s, e, k in turns], len(names)

    def embed(self, x, s, e):
        st = self.ex.create_stream()
        st.accept_waveform(SR, x[int(s * SR):int(e * SR)])
        st.input_finished()
        v = np.array(self.ex.compute(st), dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def fold_small(self, x, turns):
        """turns [(s, e, k)]: the turns of minor clusters re-assigned to the nearest major speaker"""
        tot = {}
        for s, e, k in turns:
            tot[k] = tot.get(k, 0.0) + e - s
        speech = sum(tot.values()) or 1.0
        big = [k for k, v in tot.items() if v >= self.min_s or v / speech >= self.min_share]
        if not big:
            big = [max(tot, key=tot.get)]
        if len(big) == len(tot):
            return turns
        cent = {}
        for k in big:                               # centroid from the speaker's 20 longest turns
            ts = sorted((t for t in turns if t[2] == k and t[1] - t[0] >= 1.0), key=lambda t: t[0] - t[1])[:20]
            if not ts:
                ts = sorted((t for t in turns if t[2] == k), key=lambda t: t[0] - t[1])[:5]
            c = np.mean([self.embed(x, s, e) for s, e, _ in ts], axis=0)
            cent[k] = c / (np.linalg.norm(c) + 1e-9)
        out = []
        for s, e, k in turns:
            if k not in cent:
                if e - s >= 0.5:
                    v = self.embed(x, s, e)
                    k = max(cent, key=lambda b: float(v @ cent[b]))
                else:                               # too short to embed: the nearest major turn in time
                    near = min((t for t in turns if t[2] in cent), key=lambda t: max(t[0] - e, s - t[1], 0))
                    k = near[2]
            out.append((s, e, k))
        return out


def merge(turns, gap=0.3):
    """one speaker's back-to-back pieces (a gap under 0.3 s) become one turn"""
    out = []
    for s, e, k in sorted(turns):
        if out and out[-1][2] == k and s - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(out[-1][1], e), k)
        else:
            out.append((s, e, k))
    return out
