"""How good the notes are, against the labels made on the labelling page (notes/<name>.labels.json).

Speakers -- "balanced": each labelled person's share of speech the machine gave to the speaker matched to him (the
best one-to-one matching), averaged over the people, so one who talks 90 % of the time cannot hide another; and the
share of all labelled speech ("overall"). Phrases marked as several people or unsure, and phrases the page pre-filled
that nobody confirmed, are left out.

Text -- character error rate (punctuation and spaces ignored) of the recognition and of the proofread text, over the
labelled phrases: a phrase's right text is the one typed on the page, else the proofread one unless it was put back
to the recognition ("还原识别结果"), else the recognition.
"""
import json, re
import numpy as np

PUNCT = re.compile(r"[\s，。？！、,.?!;；:：\"“”'‘’（）()…—\-]+")


def strip(t):
    return PUNCT.sub("", t or "")


def dist(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _who(turns, s, e):
    best, k = 0.0, None
    for a, b, sp in turns:
        o = min(b, e) - max(a, s)
        if o > best:
            best, k = o, sp
    return k


def speakers(turns, rows):
    """{"balanced", "overall", "unassigned", "people", "found"} of the turns [[s, e, label]] against labelled rows"""
    from scipy.optimize import linear_sum_assignment
    W = [(w[1], max(w[2], w[1] + 0.05), r["l"]) for r in rows
         if r.get("l") in tuple("ABCDEFGHI") and not r.get("ai") for w in r["w"]]
    tot = sum(e - s for s, e, _ in W)
    if not tot:
        return None
    hs, gs = sorted({t[2] for t in turns}), sorted({g for _, _, g in W})
    M = np.zeros((max(len(hs), 1), len(gs)))       # seconds: found speaker x labelled person
    per = np.zeros(len(gs))
    miss = 0.0
    for s, e, g in W:
        per[gs.index(g)] += e - s
        k = _who(turns, s, e)
        if k is None:
            miss += e - s
        else:
            M[hs.index(k), gs.index(g)] += e - s
    R = M / np.maximum(per, 1e-9)                    # each person's share given to each found speaker
    a, b = linear_sum_assignment(-R)
    balanced = R[a, b].sum() / len(gs)
    a, b = linear_sum_assignment(-M)
    return {"balanced": balanced, "overall": M[a, b].sum() / tot, "unassigned": miss / tot,
            "people": len(gs), "found": len(hs)}


def text(rows):
    """{"recognition": cer, "proofread": cer, "chars"} over the labelled rows"""
    E0 = E1 = N = 0
    for r in rows:
        if not (r.get("l") or r.get("t") or r.get("sd")):
            continue
        orig = "".join(w[0] for w in r["w"])
        proof = r["sug"] if r.get("sug") else orig
        right = r.get("t") or (orig if r.get("sd") == "no" else proof)
        g = strip(right)
        E0 += dist(g, strip(orig)); E1 += dist(g, strip(proof)); N += len(g)
    return {"recognition": E0 / N, "proofread": E1 / N, "chars": N} if N else None


def report(base):
    rec = json.load(open(base + ".json"))
    lab = json.load(open(base + ".labels.json"))
    from .labeler import suggestions
    rows = lab["rows"]
    suggestions(rec, rows)                           # the proofread text of each phrase (unless decided already)
    sp = speakers((rec.get("diar") or {}).get("turns") or [], rows)
    if sp:
        print(f"speakers: {sp['people']} labelled, {sp['found']} found; balanced {sp['balanced']:.1%}, "
              f"overall {sp['overall']:.1%}, speech with no speaker {sp['unassigned']:.1%}")
    tx = text(rows)
    if tx:
        print(f"text: character errors {tx['recognition']:.2%} recognised -> {tx['proofread']:.2%} proofread "
              f"({tx['chars']} characters)")
