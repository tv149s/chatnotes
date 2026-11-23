"""Audio in: any file ffmpeg reads (or a 16-bit WAV without it) -> 16 kHz mono float32; and the recording cut into
pieces at pauses, the unit the recogniser works on."""
import shutil, subprocess, wave
import numpy as np

SR = 16000


def load(path):
    """the recording as 16 kHz mono float32 in [-1, 1]"""
    if shutil.which("ffmpeg"):
        out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                              "-f", "s16le", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(out, np.int16).astype(np.float32) / 32768
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2 or w.getframerate() != SR:
            raise SystemExit(f"{path}: needs ffmpeg (or a 16 kHz 16-bit WAV)")
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        return x


def save_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def pieces(x, max_s=25.0, min_speech_s=0.3):
    """[(start, end)] seconds: stretches of speech cut at pauses -- after 0.6 s of quiet once a piece has 8 s, after
    1.2 s once it has 1.5 s, and in any case at max_s (Whisper reads at most 30 s at a time; cutting at a pause keeps
    words whole, and pieces of a sentence or a few keep the context the recogniser needs). Speech/quiet: energy per
    20 ms against the recording's own level."""
    fr = SR // 50
    n = len(x) // fr
    if n == 0:
        return []
    e = np.sqrt((x[:n * fr].reshape(n, fr) ** 2).mean(1))
    loud = e > max(0.004, np.percentile(e, 60) * 0.5)
    out, start, quiet, speech = [], None, 0, 0
    for i, v in enumerate(loud):
        if start is None:
            if v:
                start, quiet, speech = i, 0, 1
            continue
        if v:
            quiet = 0; speech += 1
        else:
            quiet += 1
        seg_s, q_s = (i - start + 1) * 0.02, quiet * 0.02
        if (q_s >= 0.6 and seg_s >= 8) or (q_s >= 1.2 and seg_s >= 1.5) or seg_s >= max_s:
            if speech * 0.02 >= min_speech_s:
                out.append((start, i - quiet + 1))
            start = None
    if start is not None and speech * 0.02 >= min_speech_s:
        out.append((start, n))
    pad = 10                                          # 0.2 s each side
    return [(max(0, a - pad) * 0.02, min(n, b + pad) * 0.02) for a, b in out]
