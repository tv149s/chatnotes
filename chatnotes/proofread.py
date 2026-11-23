"""Whole-text proofreading of a transcript with a large language model.

Each piece of a long recording is recognised on its own, so the same-sound errors that the context settles stay in
(录过节目 -> 路过节目, 吃老本 -> 吃老短, 黄仁勋 -> 黄仁新). Here an LLM reads the recording as a whole:

  1. what it is about: a summary if there is one + the names and terms it picks from the text
  2. per section of ~10 minutes: its field and that field's vocabulary (a long talk moves between subjects)
  3. windows of ~WIN characters with the pieces just before and after as context; for every piece it sees the main
     recognition and, when there is one, a second recogniser's (they go wrong in different places); it returns only
     the pieces it corrects
  4. every change is checked on its own (apply_guarded): where both recognisers heard the same, only a change to
     characters that sound the same passes (the sound was right, the writing wrong) -- the speaker's own wording and
     dialect stay; elsewhere a short change or one that sounds alike passes; a rewrite, words never heard, or a
     dialect word turned into Mandarin are refused
  5. the user's own vocabulary (names, terms): found by (loose) sound over the whole text, each confirmed in its
     sentence by the model

On a fully reviewed 27-minute two-person recording: 75 % of its changes right, 8 % wrong, character errors -33 %.

Any OpenAI-compatible chat endpoint works (LM Studio, llama.cpp server, vLLM, Ollama, a hosted API):
  CHATNOTES_LLM_URL    default http://127.0.0.1:1234/v1/chat/completions
  CHATNOTES_LLM_MODEL  the model name the server expects
  CHATNOTES_LLM_KEY    optional bearer token
  CHATNOTES_LLM_EXTRA  optional JSON merged into each request, e.g. '{"reasoning_effort": "none"}' for a thinking model
The prompts are written for Chinese; the pieces keep their timing (only their text changes).
"""
import asyncio, difflib, json, os, re, sys, time
import aiohttp
from pypinyin import lazy_pinyin

LLM = os.environ.get("CHATNOTES_LLM_URL", "http://127.0.0.1:1234/v1/chat/completions")
MODEL = os.environ.get("CHATNOTES_LLM_MODEL", "")
KEY = os.environ.get("CHATNOTES_LLM_KEY", "")
EXTRA = json.loads(os.environ.get("CHATNOTES_LLM_EXTRA", "{}") or "{}")
WIN = 1200                      # characters of transcript per request
SECTION = 4000                  # characters (~10 minutes of talk) sharing one field and vocabulary
CTX = 2                         # pieces before / after shown as context only

PUNCT = re.compile(r"[\s，。？！、,.?!;；:：\"“”'‘’（）()…—\-]+")

TERMS_PROMPT = """下面是一段录音的会议纪要和部分自动转写（有同音错字）。请列出录音里出现的人名、机构、产品、地名和专业术语的**正确写法**，
每个一行，只写词本身，不超过 40 个。转写里写错的（同音字），按纪要和常识写成正确的。只输出词表，不要别的。"""

HOMO_PROMPT = """下面每一条是一句录音转写，以及其中一个词的候选改法：这个词和这段话题里的一个专有词汇**读音相同或几乎相同**，
可能是语音识别选错了字。话题领域：{field}

请逐条判断：按这句话的意思，说话人说的是不是候选词？
- 是（原来的写法在这里说不通，或者明显是候选词的意思）→ 输出这条的编号
- 不是（原来的写法在这里本来就说得通，例如"曲线救国"里的"曲线"）→ 不输出
只输出要改的编号，用逗号分开，例如：1,4,5。都不改就输出 NONE。"""

# accents that merge sounds (southern Mandarin): zh/z, ch/c, sh/s, n/l, and -ng/-n
def _norm(py):
    py = re.sub(r"^(zh|ch|sh)", lambda m: m.group(1)[0], py)
    py = re.sub(r"^n", "l", py)
    return re.sub(r"ng$", "n", py)


_ASP = {"k": "g", "p": "b", "t": "d", "c": "z", "q": "j"}


def _norm_loose(py):
    py = _norm(py)
    return (_ASP.get(py[0], py[0]) + py[1:]) if py else py


def homophone_candidates(text, terms, loose=False):
    """(start, end, term) for every stretch of `text` that sounds like one of `terms` but is written otherwise.
    loose: also g/k, b/p, d/t, z/c, j/q taken as the same (for the user's own words only)"""
    nz = _norm_loose if loose else _norm
    chars = list(text)
    py = [(nz(lazy_pinyin(c)[0]) if "\u4e00" <= c <= "\u9fff" else None) for c in chars]
    out = []
    for term in terms:
        if not (2 <= len(term) <= 6) or not all("\u4e00" <= c <= "\u9fff" for c in term):
            continue
        tp = [nz(p) for p in lazy_pinyin(term)]
        L = len(term)
        for i in range(len(chars) - L + 1):
            if py[i:i + L] == tp and text[i:i + L] != term:
                out.append((i, i + L, term))
    return out


SECTION_PROMPT = """下面是一段录音其中一部分的自动转写（有同音错字）。请：
1. 用一行写出这部分谈的是什么领域、什么话题（例如"房地产投资：二手房、化债周期、拆迁"）
2. 列出这个领域、这个话题里**很可能出现的专有词汇和常用说法**（正确写法），30～60 个，每个一行。
   重点是转写里看起来写错了的词应该是什么（例如转写里"划斩""花站"在讲债务时应是"化债"，"抛手"应是"抛售"），
   也包括这个话题常用、但转写里可能听错的词。只写词，不要解释。
第一行写领域，之后每行一个词。"""

PROOF_PROMPT = """你是中文语音转写的校对员。下面是一段录音逐句的自动转写，每句有两个识别结果：
"主" 是主识别（通常更准），"备" 是另一个模型的识别（错的地方往往不同，可以参考）。

录音主题和纪要：
{topic}

本录音里的人名和术语（正确写法）：
{terms}

{vocab}这一部分的话题领域：{field}
这个领域里常用的专有词汇（转写里听起来像但写错的，多半是这些词）：
{lexicon}

请结合上下文，只改正**识别错误**：
1. 同音字、近音字（例如"路过节目"应为"录过节目"，"吃老短/吃老梗，老短吃光了"应为"吃老本，老本吃光了"）
2. 人名、术语、这个领域的专有词汇写错的，按上面的词表改（先想这句话在这个领域里说的是什么）
3. 两个识别结果不同时，按上下文选更合理的，或者合成一句
不要做的：
- 不要润色、不要改口语（"那个""就是""嗯"、重复、倒装都保留）、不要增删内容、不要补全没说完的话、不要在句子前后加字
- 方言词和口头语保留原样（例如"晓得""侬""伐""嘞""蛮好"），不要改成普通话说法
- 听不清又没法从上下文确定的，保持原样
- "上文""下文"只是参考，不要输出它们

只输出需要改的句子，每行一个 JSON：{{"id": 句子编号, "text": "改正后的整句"}}。全都不用改就输出 NONE。"""


def strip(t):
    return PUNCT.sub("", t or "")


def sounds_alike(a, b):
    if not a or not b:
        return False
    pa, pb = " ".join(lazy_pinyin(a)), " ".join(lazy_pinyin(b))
    return difflib.SequenceMatcher(None, pa, pb).ratio() >= 0.6


def same_sound(a, b):
    return lazy_pinyin(a) == lazy_pinyin(b)


# the speaker's own words, never "corrected" into Mandarin (谁跟你晓得 -> 讲的 would be wrong)
DIALECT = re.compile(r"晓得|侬|伐|嘞|蛮|阿拉|勿|晓|啥|咋|俺|咱|甭|忒|贼|嘛|呗|咯|哒")


def apply_guarded(raw, fast, new):
    """the correction, change by change: (text to keep, [why each refused change was refused]).

    What the speaker said is kept, even when it is not the usual wording. So where Whisper and SenseVoice -- two recognisers listening on their own -- heard the same,
    only a change of characters that sound the same passes (划债 -> 化债: the sound was right, the writing wrong);
    先前 -> 先决, 晓得 -> 讲的 are refused. Where they heard different things, a short change or one that sounds alike
    passes; a long one that does not, or words never heard, is refused. One bad change no longer costs the good
    ones in the same piece."""
    if not strip(new):
        return raw, ["emptied"]
    a, b = strip(raw), strip(new)
    if a == b:
        return new, []                                       # punctuation only
    if difflib.SequenceMatcher(None, a, b).ratio() < 0.6:
        return raw, ["rewritten"]
    if abs(len(b) - len(a)) > max(3, 0.25 * len(a)):
        return raw, ["length"]
    f = strip(fast)
    out, why = [], []
    sm = difflib.SequenceMatcher(None, raw, new, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        old, nw = raw[i1:i2], new[j1:j2]
        if op == "equal" or (not strip(old) and not strip(nw)):
            out.append(nw if op != "equal" else old); continue
        so, sn = strip(old), strip(nw)
        # the changed characters with a neighbour on each side, found as they are in the other recognition
        heard_same = bool(so) and bool(f) and strip(raw[max(0, i1 - 1):i2 + 1]) in f
        if DIALECT.search(so) and not DIALECT.search(sn):
            ok, reason = False, f"dialect {old!r}"
        elif op == "insert" and len(sn) > 1:
            ok, reason = False, f"added {nw!r}"
        elif heard_same:
            ok = same_sound(so, sn)
            reason = None if ok else f"both heard {old!r}, not {nw!r}"
        elif len(so) + len(sn) <= 4 or (op == "replace" and sounds_alike(so, sn)):
            ok, reason = True, None
        else:
            ok, reason = False, f"span {old!r} -> {nw!r}"
        if ok:
            out.append(nw)
        else:
            out.append(old); why.append(reason)
    return "".join(out), why


async def ask(http, system, user, max_tokens=2000):
    body = dict(EXTRA, model=MODEL, temperature=0, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    hdr = {"Authorization": f"Bearer {KEY}"} if KEY else {}
    async with http.post(LLM, json=body, headers=hdr, timeout=aiohttp.ClientTimeout(total=300)) as r:
        r.raise_for_status()
        return (await r.json())["choices"][0]["message"]["content"].strip()


def line(i, x):
    fast = (x.get("fast") or "").strip()
    main = x.get("text", "").strip()
    return f"[{i}] 主：{main}" + (f"\n    备：{fast}" if fast and strip(fast) != strip(main) else "")


HOMOPHONE = os.environ.get("CHATNOTES_FIELD_HOMOPHONES", "0") == "1"   # off: the model's own field vocabulary
# picks up misrecognised words now and then, and matching it by sound then spread them (it made results worse)


VOCAB_PROMPT = """下面每一条是一句录音转写，以及其中一个词的候选改法：候选词来自**用户自己的词库**（用户常说的人名、公司名、术语，
写法一定正确），和句子里这个词读音相同或相近，可能是语音识别写错了。

请逐条判断：按这句话的意思，说话人说的是不是候选词？
- 是 → 输出这条的编号
- 不是（原来的词在这里本来就说得通，和词库里的词无关）→ 不输出
只输出要改的编号，用逗号分开，例如：1,4,5。都不改就输出 NONE。"""


async def vocab_pass(http, out, vocab):
    """the user's own words, found by (loose) sound over the whole text and confirmed sentence by sentence. Applied
    without the both-heard-the-same rule: the user's word is the authority on how a name is written"""
    terms = [w for w in vocab if 2 <= len(w) <= 6 and all("\u4e00" <= c <= "\u9fff" for c in w)]
    if not terms:
        return 0
    cands = []
    for k, x in enumerate(out):
        for i1, i2, term in homophone_candidates(x["proof"], terms, loose=True):
            cands.append((k, i1, i2, term))
    n = 0
    for c0 in range(0, len(cands), 30):
        chunk = cands[c0:c0 + 30]
        q = "\n".join(f"{m + 1}. 句子：{out[k]['proof']}\n   \"{out[k]['proof'][i1:i2]}\" → \"{term}\""
                      for m, (k, i1, i2, term) in enumerate(chunk))
        try:
            ans = await ask(http, VOCAB_PROMPT, q, 200)
        except Exception:
            continue
        pick = {int(v) - 1 for v in re.findall(r"\d+", ans) if 0 < int(v) <= len(chunk)}
        for m in sorted(pick, key=lambda m: (chunk[m][0], -chunk[m][1])):
            k, i1, i2, term = chunk[m]
            t = out[k]["proof"]
            if len(t) < i2 or t[i1:i2] == term:
                continue
            out[k]["proof"] = t[:i1] + term + t[i2:]
            out[k].setdefault("vocab", []).append(f"{t[i1:i2]}->{term}"); n += 1
    return n


async def proofread(segs, summary="", vocab=()):
    """segs: the transcript's pieces sorted by time, [{"at", "len", "text", "fast" (optional second recognition)}].
    -> {"segments": [{"at", "len", "raw", "fast", "proof", "changed", "rejected"?, "vocab"?}], "terms", "sections",
    "secs", "vocab_fixes"}. A request that fails leaves its pieces as they were."""
    t0 = time.time()
    async with aiohttp.ClientSession() as http:
        text = "".join(x.get("text", "") for x in segs)
        sample = text if len(text) <= 9000 else "".join(text[k:k + 3000] for k in (0, len(text) // 2, len(text) - 3000))
        try:
            terms = await ask(http, TERMS_PROMPT, f"纪要：\n{summary or '（无）'}\n\n转写：\n{sample}", 600)
        except Exception:
            terms = ""
        terms = "\n".join(t.strip(" -•·0123456789.、") for t in terms.splitlines() if t.strip())[:800]
        vocab = [w for w in (vocab or []) if w.strip()]
        vocab_line = ("用户自己的词库（这些写法一定正确；听起来像的词多半就是它们）：\n" + "、".join(vocab[:300]) + "\n\n"
                      if vocab else "")
        topic = (summary or "（无，按转写内容判断）")[:1500]
        out = [{"at": x["at"], "len": x.get("len", 0), "raw": x.get("text", ""), "fast": x.get("fast", ""),
                "proof": x.get("text", "")} for x in segs]
        # the field and its vocabulary, per section (a long talk moves from one subject to another)
        sec_of, sections = [], []
        k0, n0 = 0, 0
        for k, x in enumerate(segs):
            n0 += len(x.get("text", ""))
            if n0 >= SECTION or k == len(segs) - 1:
                sections.append((k0, k + 1)); k0, n0 = k + 1, 0
        lex = []
        for a, b in sections:
            part = "".join(x.get("text", "") for x in segs[a:b])[:SECTION + 2000]
            try:
                ans = await ask(http, SECTION_PROMPT, part, 700)
            except Exception:
                ans = ""
            lines = [t.strip(" -•·0123456789.、") for t in ans.splitlines() if t.strip()]
            lex.append((lines[0][:120] if lines else "（未知）", "、".join(lines[1:61])))
        sec_of = [next(q for q, (a, b) in enumerate(sections) if a <= k < b) for k in range(len(segs))]
        i = 0
        while i < len(segs):
            j, n = i, 0
            while j < len(segs) and (n < WIN or j == i):
                n += len(segs[j].get("text", "")); j += 1
            before = "\n".join(line(k, segs[k]) for k in range(max(0, i - CTX), i))
            after = "\n".join(line(k, segs[k]) for k in range(j, min(len(segs), j + CTX)))
            body = ((f"上文（只作参考）：\n{before}\n\n" if before else "") + "要校对的句子：\n"
                    + "\n".join(line(k, segs[k]) for k in range(i, j))
                    + (f"\n\n下文（只作参考）：\n{after}" if after else ""))
            try:
                field, lexicon = lex[sec_of[i]]
                ans = await ask(http, PROOF_PROMPT.format(topic=topic, terms=terms or "（无）", field=field,
                                                          lexicon=lexicon or "（无）", vocab=vocab_line), body)
            except Exception as e:
                print(f"  window {i}-{j}: {type(e).__name__}", file=sys.stderr)
                ans = ""
            for m in re.finditer(r"\{[^{}]*\}", ans):
                try:
                    d = json.loads(m.group(0))
                    k = int(d["id"]); new = str(d["text"]).strip()
                except Exception:
                    continue
                if not i <= k < j:
                    continue
                kept, why = apply_guarded(out[k]["raw"], out[k]["fast"], new)
                out[k]["proof"] = kept
                if why:
                    out[k].setdefault("rejected", []).append({"text": new, "why": "; ".join(why)})
            i = j
        # 3b. the user's own vocabulary (always: the words are his, unlike the model's lexicon)
        nv = await vocab_pass(http, out, vocab) if vocab else 0
        # 4. the field's own words written with other characters of the same sound (抛手 -> 抛售, 金奎花 -> 金葵花):
        # found by pinyin over the whole text, each confirmed by the model in its sentence
        for q, (a, b) in enumerate(sections if HOMOPHONE else []):
            field, lexicon = lex[q]
            terms_q = [t for t in re.split(r"[、\n]", lexicon + "\n" + terms) if t.strip()]
            cands = []
            for k in range(a, b):
                for i1, i2, term in homophone_candidates(out[k]["proof"], [t.strip() for t in terms_q]):
                    cands.append((k, i1, i2, term))
            if not cands:
                continue
            for c0 in range(0, len(cands), 30):
                chunk = cands[c0:c0 + 30]
                ask_text = "\n".join(f"{n + 1}. 句子：{out[k]['proof']}\n   \"{out[k]['proof'][i1:i2]}\" → \"{term}\""
                                     for n, (k, i1, i2, term) in enumerate(chunk))
                try:
                    ans = await ask(http, HOMO_PROMPT.format(field=field), ask_text, 200)
                except Exception:
                    continue
                pick = {int(v) - 1 for v in re.findall(r"\d+", ans) if 0 < int(v) <= len(chunk)}
                for n in sorted(pick, key=lambda n: (chunk[n][0], -chunk[n][1])):
                    k, i1, i2, term = chunk[n]
                    t = out[k]["proof"]
                    if t[i1:i2] == chunk[n][3] or len(t) < i2:
                        continue
                    new = t[:i1] + term + t[i2:]
                    kept, why = apply_guarded(t, out[k]["fast"], new)
                    if not why:
                        out[k]["proof"] = kept
                        out[k].setdefault("homophone", []).append(f"{t[i1:i2]}->{term}")
    for x in out:
        x["changed"] = strip(x["proof"]) != strip(x["raw"])
    return {"model": MODEL, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "terms": terms,
            "sections": [{"from": segs[a]["at"], "field": f, "lexicon": l} for (a, b), (f, l) in zip(sections, lex)],
            "secs": round(time.time() - t0), "vocab_fixes": nv, "segments": out}


MINUTES_PROMPT = ("下面是一段会议、讲座或谈话的自动转写（带时间点，识别会有错字、同音字，按上下文理解，人名和专有名词拿不准就照原样"
                  "写并加问号，不要编造）。写中文纪要：第一行一句话说明主题；然后分条列出要点；再列出提到的人名、公司、数字和日期；"
                  "最后如果有待办或结论单独列出。只写听到的内容，不要推测或评论。用纯文本，要点用 1. 2. 3. 编号。")


async def minutes(transcript):
    """the minutes of a transcript (one request)"""
    async with aiohttp.ClientSession() as http:
        return await ask(http, MINUTES_PROMPT, transcript[:60000], 1500)


def proofread_sync(segs, summary="", vocab=()):
    return asyncio.run(proofread(segs, summary, vocab))
