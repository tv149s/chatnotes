"""Speaker diarization, profile first: a person tells voices apart by what each voice is like over the whole
recording, then decides who says each bit. So:

  1. profiles   reliable stretches only (>= 2 s of continuous speech in the first pass, cut into 2 s chunks): voice
                embedding (timbre) + delivery (pitch level and range, loudness, how fast the voice moves). Cluster
                them; the number of voices is the k (1..6) that separates best (silhouette), stray groups of a few
                chunks (a cough, two voices at once) folded into the nearest real one. Each cluster = one profile.
  2. assign     every 1 s window (0.25 s hop) over the speech is scored against each profile (embedding
                similarity + how well its delivery fits the profile), then one Viterbi pass with a price on
                switching speakers -- a voice does not change every quarter second -- gives who spoke when.
  3. refine     profiles re-estimated from step 2, assignment once more.

diarize(x, base) -> (turns [[start, end, "A"], ...], number of speakers). base = the first pass's turns: where
someone speaks (its own speaker labels are not used unless k_from_base).
"""
import os, warnings
import numpy as np
import sherpa_onnx as so

SR = 16000
_EX = [None]


HOP, WIN = 160, 640


def configure(emb_model, threads=1):
    """the speaker-embedding model (a sherpa-onnx speaker embedding .onnx, e.g. 3D-Speaker CAM++)"""
    _EX[0] = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=emb_model, num_threads=threads))


def embed(seg):
    if _EX[0] is None:
        raise RuntimeError("chatnotes.diarize.profile.configure(emb_model) first")
    EX = _EX[0]
    st = EX.create_stream()
    st.accept_waveform(SR, seg)
    st.input_finished()
    v = np.array(EX.compute(st), dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def frames(seg):
    n = max(0, (len(seg) - WIN) // HOP + 1)
    if n == 0:
        return np.zeros((0, WIN), np.float32)
    return seg[np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]]


def delivery(seg):
    """pitch median (semitones re 100 Hz), pitch spread, loudness (dB), pitch movement per second"""
    fr = frames(seg)
    if len(fr) < 5:
        return None
    fr = fr - fr.mean(1, keepdims=True)
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-9)
    w = fr * np.hanning(WIN)[None, :]
    ac = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * WIN)) ** 2)[:, :WIN]
    ac = ac / (ac[:, :1] + 1e-9)
    lo, hi = SR // 400, SR // 70
    lag = lo + ac[:, lo:hi].argmax(1)
    voiced = (ac[np.arange(len(ac)), lag] > 0.45) & (e > e.max() - 30)
    if voiced.sum() < 5:
        return None
    st = 12 * np.log2((SR / lag[voiced]) / 100.0)
    move = np.abs(np.diff(st)).mean() * 100 if len(st) > 1 else 0.0
    return np.array([np.median(st), np.percentile(st, 90) - np.percentile(st, 10), np.median(e[voiced]), move])


def feats_local(x, spans, min_emb, dim=None):
    """[(embedding or None, delivery or None)] for each (start, end) span, one after the other"""
    out = []
    for a, b in spans:
        seg = x[int(a * SR):int(b * SR)]
        out.append((embed(seg) if b - a >= min_emb else None, delivery(seg)))
    return out


# set by chatnotes.diarize.parallel to spread the spans over a pool of processes (one span after another uses one core
# however many it is given); same signature and result as feats_local
FEATS = None


def feats(x, spans, min_emb, dim=None):
    res = (FEATS or feats_local)(x, spans, min_emb)
    if dim is None:
        dim = next((len(e) for e, _ in res if e is not None), 192)
    E = np.array([e if e is not None else np.zeros(dim, np.float32) for e, _ in res])
    P = np.array([d if d is not None else np.full(4, np.nan) for _, d in res])
    return E, P


def speech_regions(x):
    """energy VAD: [(start, end)] seconds of speech, gaps < 0.3 s bridged"""
    fr = SR // 50
    n = len(x) // fr
    e = 20 * np.log10(np.sqrt((x[:n * fr].reshape(n, fr) ** 2).mean(1)) + 1e-9)
    thr = max(np.percentile(e, 20) + 10, e.max() - 45)
    on = e > thr
    out, s, q = [], None, 0
    for i, v in enumerate(on):
        if v:
            s = i if s is None else s
            q = 0
        elif s is not None:
            q += 1
            if q > 15:
                out.append((s * 0.02, (i - q + 1) * 0.02)); s, q = None, 0
    if s is not None:
        out.append((s * 0.02, n * 0.02))
    return [(a, b) for a, b in out if b - a >= 0.3]


def silhouette(Dm, lab):
    ks = sorted(set(lab))
    if len(ks) < 2:
        return -1.0
    s = []
    for i in range(len(lab)):
        a = Dm[i, lab == lab[i]].mean() if (lab == lab[i]).sum() > 1 else 0
        b = min(Dm[i, lab == k].mean() for k in ks if k != lab[i])
        s.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(s))


def agglo(Dm, k):
    """average-linkage agglomerative clustering into k groups (scipy when there, else a plain loop)"""
    try:
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        Z = linkage(squareform(np.clip((Dm + Dm.T) / 2, 0, None), checks=False), "average")
        return fcluster(Z, k, "maxclust") - 1
    except ImportError:
        pass
    groups = [[i] for i in range(len(Dm))]
    while len(groups) > k:
        best, bi, bj = 9e9, 0, 1
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d = Dm[np.ix_(groups[i], groups[j])].mean()
                if d < best:
                    best, bi, bj = d, i, j
        groups[bi] += groups[bj]
        del groups[bj]
    lab = np.zeros(len(Dm), int)
    for g, idx in enumerate(groups):
        lab[idx] = g
    return lab


W_DELIV = [0.15]


def distances(E, P, pz):
    """1 - cosine on the embeddings + 0.15 x scaled distance of the delivery features"""
    De = 1 - E @ E.T
    Z = (P - pz[0]) / pz[1]
    Dp = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).mean(-1))
    return De + W_DELIV[0] * Dp


def diarize(x, max_k=6, switch=4.0, base=None, k_from_base=False, w_delivery=0.15, w_prof=1.0):
    """base: the first pass's turns [[s, e, label]] (chatnotes.diarize.base: pyannote segmentation + CAM++ clustering). It
    decides WHERE someone speaks (it misses ~2% of speech, an energy gate missed 34% of a quiet meeting); this
    second pass decides WHO, from profiles of each voice"""
    if base is None:
        raise ValueError("base: the first pass's turns (chatnotes.diarize.base.FirstPass)")
    if not base:
        return [], 0
    # speech regions = the first pass's turns merged
    regs = []
    for s0, e0, _ in sorted(base):
        if regs and s0 - regs[-1][1] < 0.2:
            regs[-1][1] = max(regs[-1][1], e0)
        else:
            regs.append([s0, e0])
    # 1. profiles from reliable stretches: the first pass's turns of >= 2 s, in 2 s chunks
    chunks = []
    for s0, e0, _ in base:
        t = s0
        while e0 - t >= 2.0:
            chunks.append((t, t + 2.0)); t += 2.0
    if len(chunks) < 3:
        return [[round(a, 2), round(b, 2), "A"] for a, b in regs], 1
    E, P = feats(x, chunks, 0.0)
    ok = ~np.isnan(P).any(1)
    pz = (np.nanmean(P, 0), np.nanstd(P, 0) + 1e-6)
    P = np.where(np.isnan(P), pz[0], P)
    Dm = distances(E, P, pz)
    W_DELIV[0] = w_delivery
    Dm = distances(E, P, pz)
    best_k, best_s, lab = 1, 0.10, np.zeros(len(E), int)
    if k_from_base:
        # the first pass's count (its small clusters folded in): only the WHO is redone here
        kb = len({k for _, _, k in base})
        if kb >= 2:
            best_k, lab = kb, agglo(Dm, kb)
    else:
        # a long recording always has a few odd stretches (a cough, a door, two voices at once) that cluster alone:
        # demanding no tiny cluster at all left only k=1 for every recording over ~20 min. So: cut into
        # more groups, call a group of fewer than `small` stretches noise, fold it into the nearest real group
        small = max(int(os.environ.get("DIAR2_SMALL_MIN", "3")), int(float(os.environ.get("DIAR2_SMALL_FRAC", "0.03")) * len(E)))
        for k in range(2, min(max_k, len(E) - 1) + 1):
            l = None
            for m in range(k, min(k + 20, len(E)) + 1):
                cand = agglo(Dm, m)
                cnt = np.bincount(cand)
                big = [g for g in range(len(cnt)) if cnt[g] >= small]
                if len(big) == k:
                    l = cand; break
                if len(big) > k:
                    break
            if l is None:
                continue
            big_idx = {g: q for q, g in enumerate(big)}
            new_l = np.zeros(len(l), int)
            for i, g in enumerate(l):
                if g in big_idx:
                    new_l[i] = big_idx[g]
                else:                                   # noise: to the real group it is closest to on average
                    new_l[i] = int(np.argmin([Dm[i, l == b].mean() for b in big]))
            sc = silhouette(Dm, new_l)
            if sc > best_s:
                best_k, best_s, lab = k, sc, new_l
    if best_k == 1:
        return [[round(a, 2), round(b, 2), "A"] for a, b in regs], 1
    # 2./3. 1 s windows, 0.25 s hop, over every speech region; each 10 ms frame votes over the windows covering it
    win = []
    for a, b in regs:
        t = a
        while True:
            win.append((t, min(t + 1.0, b)))
            if t + 1.0 >= b:
                break
            t += 0.25
    WE, WP = feats(x, win, 0.4, dim=E.shape[1])
    lab_w = None
    prof_p = [(P[lab == k].mean(0), P[lab == k].std(0) + pz[1] * 0.3) for k in range(best_k)]
    for it in range(2):
        if it == 0:
            prof_e = np.array([E[lab == k].mean(0) for k in range(best_k)])
        else:
            prof_e = np.array([WE[lab_w == k].mean(0) if (lab_w == k).sum() > 3 else prof_e[k] for k in range(best_k)])
        prof_e = prof_e / (np.linalg.norm(prof_e, axis=1, keepdims=True) + 1e-9)
        S = 8.0 * (WE @ prof_e.T)
        for k, (mu, sd) in enumerate(prof_p):
            z = (WP - mu) / sd
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)       # a window with no pitch: no delivery score
                S[:, k] += w_prof * np.nan_to_num(-0.5 * np.nanmean(z ** 2, axis=1), nan=0.0)
        n, K = len(win), best_k
        back = np.zeros((n, K), int)
        cur = S[0].copy()
        for i in range(1, n):
            gap = win[i][0] - win[i - 1][1]
            pen = switch * (0.3 if gap > 0.2 else 1.0)
            cand = cur[:, None] - pen * (1 - np.eye(K))
            back[i] = cand.argmax(0)
            cur = cand.max(0) + S[i]
        lab_w = np.zeros(n, int)
        lab_w[-1] = cur.argmax()
        for i in range(n - 1, 0, -1):
            lab_w[i - 1] = back[i, lab_w[i]]
    F = int(max(b for _, b in regs) * 100) + 1
    votes = np.zeros((F, best_k))
    for (a, b), k in zip(win, lab_w):
        votes[int(a * 100):int(b * 100), k] += 1
    turns = []
    for a, b in regs:
        for f in range(int(a * 100), min(int(b * 100), F)):
            k = int(votes[f].argmax())
            t = f / 100
            if turns and turns[-1][2] == k and t - turns[-1][1] < 0.05:
                turns[-1][1] = t + 0.01
            else:
                turns.append([t, t + 0.01, k])
    names, out = {}, []
    for s0, e0, k in turns:
        names.setdefault(k, chr(ord("A") + len(names)))
        out.append([round(s0, 2), round(e0, 2), names[k]])
    return out, best_k
