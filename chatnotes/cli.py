"""chatnotes command line.

  chatnotes run meeting.m4a [--out notes/] [--models ~/chatnotes-models] [--lang zh] [--vocab words.txt] [--minutes]
      recognise (Whisper) -> proofread (LLM) -> who spoke when -> notes/meeting.json, notes/meeting.md, notes/meeting.wav
  chatnotes label notes/ [--port 8765]
      the labelling page for the recordings in notes/ (who spoke each phrase, corrected text)
  chatnotes eval notes/meeting
      speaker diarization and recognition against the labels made on that page
"""
import argparse, json, os, sys, time


def _speakers(segs, turns):
    """each piece and each word: the speaker who talks most during it"""
    def who(s, e):
        best, k = 0.0, ""
        for a, b, sp in turns:
            if a >= e:
                break
            o = min(b, e) - max(a, s)
            if o > best:
                best, k = o, sp
        return k
    for x in segs:
        x["spk"] = who(x["at"], x["at"] + x["len"])
        for w in x.get("words") or []:
            w[3:] = [who(w[1], max(w[2], w[1] + 0.05))]


def _markdown(name, rec):
    out = [f"# {name}", ""]
    if rec.get("minutes"):
        out += ["## Minutes", "", rec["minutes"], ""]
    out += ["## Transcript", ""]
    many = (rec.get("diar") or {}).get("speakers", 0) > 1
    for x in rec["segments"]:
        t = f"[{int(x['at']) // 60:02d}:{int(x['at']) % 60:02d}]"
        out.append(f"{t} " + (f"**{x['spk']}** " if many and x.get("spk") else "") + x["text"]
                   + (" 🖊️" if x.get("asr_text") else ""))
    return "\n".join(out) + "\n"


def run(a):
    from . import audio
    t0 = time.time()
    name = os.path.splitext(os.path.basename(a.audio))[0]
    os.makedirs(a.out, exist_ok=True)
    x = audio.load(a.audio)
    spans = audio.pieces(x)
    print(f"{name}: {len(x) / audio.SR / 60:.1f} min, {len(spans)} pieces", file=sys.stderr)

    from .asr import Recognizer
    rec_ = Recognizer(a.whisper, device=a.device)
    lang = a.lang or rec_.language(x, spans)
    segs = []
    for i, (s, e) in enumerate(spans):
        r = rec_.piece(x[int(s * audio.SR):int(e * audio.SR)], lang)
        if r["text"].strip(" .。,，?？!！"):
            segs.append({"at": round(s, 2), "len": round(e - s, 2), "text": r["text"],
                         "words": [[w, round(s + ws, 2), round(s + we, 2)] for w, ws, we in r["words"]]})
        print(f"\r  recognised {i + 1}/{len(spans)}", end="", file=sys.stderr)
    print(f"  ({lang}, {time.time() - t0:.0f} s)", file=sys.stderr)

    rec = {"audio": os.path.basename(a.audio), "audio_s": round(len(x) / audio.SR, 1), "lang": lang, "segments": segs}
    if not a.no_proofread and lang in ("zh", "yue") and segs:
        from . import proofread
        vocab = [w.strip() for w in open(a.vocab).read().replace(",", "\n").splitlines() if w.strip()] if a.vocab else []
        try:
            res = proofread.proofread_sync(segs, vocab=vocab)
            n = 0
            for seg, o in zip(segs, res["segments"]):
                if o.get("changed"):
                    seg["asr_text"], seg["text"] = seg["text"], o["proof"]; n += 1
            rec["proofread"] = {"model": res["model"], "pieces_changed": n, "secs": res["secs"]}
            print(f"  proofread: {n} of {len(segs)} pieces changed ({res['secs']} s)", file=sys.stderr)
        except Exception as e:
            print(f"  proofreading skipped: {type(e).__name__}: {e} (set CHATNOTES_LLM_URL / CHATNOTES_LLM_MODEL)",
                  file=sys.stderr)

    if not a.no_diarize:
        from .diarize import Diarizer
        t1 = time.time()
        d = Diarizer(a.models, procs=a.procs)
        try:
            turns, k = d(x, a.speakers or -1)
        finally:
            d.close()
        rec["diar"] = {"speakers": k, "turns": turns}
        _speakers(segs, turns)
        print(f"  speakers: {k} ({time.time() - t1:.0f} s)", file=sys.stderr)

    if a.minutes and segs:
        from . import proofread
        try:
            rec["minutes"] = asyncio_run(proofread.minutes("\n".join(
                f"[{int(s['at']) // 60:02d}:{int(s['at']) % 60:02d}] {s['text']}" for s in segs)))
        except Exception as e:
            print(f"  minutes skipped: {type(e).__name__}: {e}", file=sys.stderr)

    base = os.path.join(a.out, name)
    with open(base + ".json", "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    with open(base + ".md", "w") as f:
        f.write(_markdown(name, rec))
    audio.save_wav(base + ".wav", x)                 # for the labelling page
    print(f"{base}.json / .md  ({time.time() - t0:.0f} s in all)", file=sys.stderr)


def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)


def main(argv=None):
    p = argparse.ArgumentParser(prog="chatnotes", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="a recording into notes")
    r.add_argument("audio")
    r.add_argument("--out", default="notes")
    r.add_argument("--models", default=os.environ.get("CHATNOTES_MODELS", "~/chatnotes-models"),
                   help="the speaker models (scripts/download_models.sh)")
    r.add_argument("--whisper", default="deepdml/faster-whisper-large-v3-turbo-ct2")
    r.add_argument("--device", default="auto")
    r.add_argument("--lang", default="", help="zh, en, ... (default: decided once for the whole recording)")
    r.add_argument("--vocab", help="a file of names and terms, one per line (written this way when they sound alike)")
    r.add_argument("--speakers", type=int, default=0, help="the number of speakers, when known")
    r.add_argument("--procs", type=int, default=None, help="processes for diarization (default: cores - 2)")
    r.add_argument("--no-proofread", action="store_true")
    r.add_argument("--no-diarize", action="store_true")
    r.add_argument("--minutes", action="store_true", help="also write minutes (LLM)")
    lb = sub.add_parser("label", help="the labelling page")
    lb.add_argument("dir")
    lb.add_argument("--port", type=int, default=8765)
    ev = sub.add_parser("eval", help="against the labels")
    ev.add_argument("base", help="notes/meeting (the .json / .labels.json pair)")
    a = p.parse_args(argv)
    if a.cmd == "run":
        run(a)
    elif a.cmd == "label":
        from . import labeler
        labeler.serve(a.dir, a.port)
    elif a.cmd == "eval":
        from . import evaluate
        evaluate.report(a.base)


if __name__ == "__main__":
    main()
