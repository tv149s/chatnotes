"""Whisper (faster-whisper), made safe for long conversations.

Two failure modes seen on real Chinese recordings, both fixed here:

1. Language guessed piece by piece: quiet or mumbled pieces of a Mandarin talk came out as English, Korean, Russian,
   Japanese or Romanian -- the content of those pieces lost. The language is decided once for the whole recording
   (detection on its longest pieces, majority vote) and given to every piece.
2. Hallucinations: lines from subtitled videos written over real speech the model is unsure of ("请不吝点赞 订阅
   转发 打赏支持明镜与点点栏目", "中文字幕 李宗盛", "Subtitles by ..."), and the prompt read back. A piece with one is
   read again with careful settings (no prompt to read back, VAD, no carry-over of text); what is still a known
   hallucination is dropped.
"""
import os, re
from collections import Counter

# lines from subtitled videos that are never said in a conversation
HALLU = re.compile(r"请不吝点赞|打赏支持|明镜与点点|点点栏目|明镜需要|订阅明镜|欢迎订阅|中文字幕\s*[—-]|字幕[由提供志愿者制作]|"
                   r"(?i:subtitles? by)|Субтитры|DimaTorzok|Amara\.org|ご視聴|谢谢观看|謝謝觀看|简体中文|词词曲|作词|作曲|"
                   r"(?i:thanks? for watching)")
# credits of song videos: only in a short line (a real sentence may well mention subtitles or a singer)
HALLU_SHORT = re.compile(r"字幕|李宗盛|作词|作曲|编曲|词曲|演唱")
# without a prompt, Chinese comes out in traditional characters now and then; this one keeps it simplified
PROMPT_ZH = os.environ.get("CHATNOTES_PROMPT_ZH", "以下是普通话的句子，使用简体中文。")
RETRY_PROMPT_ZH = "嗯，好的，我们接着说。"      # the retry: ordinary simplified Chinese, no instruction to read back


def hallu(t):
    t = t.strip()
    return bool(HALLU.search(t) or (len(t) <= 10 and HALLU_SHORT.search(t)))


class Recognizer:
    def __init__(self, model="deepdml/faster-whisper-large-v3-turbo-ct2", device="auto", compute_type="default",
                 download_root=None):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(model, device=device, compute_type=compute_type, download_root=download_root)

    def language(self, x, spans, sr=16000, k=8):
        """the recording's language: detection on its k longest pieces, majority vote"""
        votes = Counter()
        for a, b in sorted(spans, key=lambda s: s[0] - s[1])[:k]:
            lang, prob, _ = self.m.detect_language(x[int(a * sr):int(b * sr)])
            votes[lang] += prob
        return votes.most_common(1)[0][0] if votes else None

    def _run(self, x, lang, careful):
        zh = lang in ("zh", "yue")
        prompt = (RETRY_PROMPT_ZH if careful else PROMPT_ZH) if zh else None
        segs, _ = self.m.transcribe(x, language=lang, beam_size=5, word_timestamps=True, initial_prompt=prompt,
                                    vad_filter=careful, condition_on_previous_text=not careful)
        return list(segs)

    def piece(self, x, lang):
        """one piece (<= 30 s): {"text", "words": [[word, start, end]], "retried": bool}"""
        segs = self._run(x, lang, careful=False)
        retried = False
        if any(hallu(s.text) for s in segs):
            retried = True
            again = self._run(x, lang, careful=True)
            keep = lambda ss: [s for s in ss if not hallu(s.text)]
            real = lambda ss: sum(len(s.text.strip()) for s in keep(ss))
            segs = keep(again) if real(again) >= real(segs) else keep(segs)
        return {"text": "".join(s.text for s in segs).strip(),
                "words": [[w.word, round(w.start, 2), round(w.end, 2)] for s in segs for w in (s.words or [])],
                "retried": retried}
