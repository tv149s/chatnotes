# chatnotes

> Part of [AutoPhoneAgent](https://autophoneagent.com/), the dock that lets an AI answer your own phone. See all our [open-source parts](https://autophoneagent.com/opensource.html).

Turn recordings of conversations — meetings, interviews, podcasts, a talk over coffee — into clean,
speaker-labelled notes. Made for **Mandarin Chinese** first (English works for recognition and speakers).

```
chatnotes run meeting.m4a
  → notes/meeting.md     [00:41] **B** 那我们下周二再把方案过一遍？
  → notes/meeting.json   pieces with timing, word times, speakers, the text before and after proofreading
```

What it adds on top of the open models it uses (Whisper, sherpa-onnx, an LLM of your choice):

| Step | What goes wrong without it | What chatnotes does |
|---|---|---|
| **Recognition** (faster-whisper) | Whisper guesses the language piece by piece: quiet or mumbled pieces of a Mandarin talk come out as English, Korean, Russian, Japanese — the content lost. It writes lines from subtitled videos over speech it is unsure of (`请不吝点赞 订阅 转发 打赏支持明镜与点点栏目`, `中文字幕 xxx`, `Subtitles by …`). | The language is decided once for the whole recording. A piece with a known hallucination is read again with careful settings; what is still a hallucination is dropped. |
| **Whole-text proofreading** (any OpenAI-compatible LLM) | Each piece is recognised on its own, so same-sound errors stay (`吃老本` → `吃老短`, `奥姆真理教` → `奥姆劲`, `废止` → `废纸`). | The LLM reads the whole recording: a list of names and terms, the field and vocabulary of each ~10-minute section, the pieces around each one. Every change is checked on its own: where two recognisers heard the same, only a change to characters that *sound the same* passes; dialect stays; a rewrite or words never heard are refused. Changed pieces are marked 🖊️ and keep the recognised text. Your own vocabulary (names, terms) is matched by sound and confirmed sentence by sentence. |
| **Who spoke when** (sherpa-onnx: pyannote segmentation + 3D-Speaker CAM++) | Clustering by a single threshold either merges people or splits one person into two, and the number of speakers comes out wrong. | **Profile first**: like a person, it first learns what each voice is like over the whole recording (timbre + delivery: pitch, range, loudness, movement), decides how many there are, then decides who said each second (Viterbi with a price on switching). Spread over all cores. |
| **Labelling** | No ground truth, no way to know if a change helps. | A local web page: follows the audio, tints every word by speaker, tap to pause, keys 1–9 for who spoke, edit the text in place. `chatnotes eval` measures against it. |

## Results

On our own hand-labelled Mandarin recordings (private conversations, not published), speakers' average share of
speech attributed correctly ("balanced"):

| Recording | First pass only | **Profile first** |
|---|---|---|
| 2 people (man and woman), far from the mic | 79 % | **94 %** |
| 3 people (podcast) | 66 % | **97 %** |
| 2 people (podcast) | — | **99 %** |
| 6 people (discussion) | 66 % | **82 %** |
| 2 men, one says only a few short questions | 50 % | **60 %** |

Proofreading, on a fully reviewed 27-minute two-person recording: 75 % of the LLM's changes exactly right, 8 % wrong,
character error rate −33 % (Qwen 27B). Speed: a 12-minute recording in about 70 s (GPU for Whisper, 8 CPU processes
for the speakers); an hour of audio takes about 3 minutes for the speakers.

Benchmarks on public corpora (AMI, AliMeeting) are next.

## Install

```sh
pip install "chatnotes[asr] @ https://github.com/tv149s/chatnotes/archive/refs/heads/main.zip"
curl -sL https://raw.githubusercontent.com/tv149s/chatnotes/main/scripts/download_models.sh | sh
                                         # speaker models → ~/chatnotes-models (about 35 MB)
```

(or `git clone https://github.com/tv149s/chatnotes && pip install -e "./chatnotes[asr]"`)

Also needed: `ffmpeg` (any audio format; without it, 16 kHz 16-bit WAV only).

Whisper on an NVIDIA GPU (much faster than CPU) needs the CUDA 12 libraries faster-whisper uses:

```sh
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
SP=$(python -c 'import site; print(site.getsitepackages()[0])')
export LD_LIBRARY_PATH=$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib
```

On CPU: `--device cpu` (slow for long recordings).

### The LLM for proofreading

Any OpenAI-compatible chat endpoint — a local LM Studio, llama.cpp server, vLLM or Ollama, or a hosted API.
A capable model is needed for Chinese (we use Qwen 27B, 4-bit, on one 24 GB GPU).

```sh
export CHATNOTES_LLM_URL=http://127.0.0.1:1234/v1/chat/completions
export CHATNOTES_LLM_MODEL=qwen3-27b                     # the name your server knows
export CHATNOTES_LLM_KEY=...                             # if the server wants one
export CHATNOTES_LLM_EXTRA='{"reasoning_effort": "none"}' # for a "thinking" model: answer directly
```

Without an LLM: `--no-proofread`.

## Use

```sh
chatnotes run talk.mp3 --out notes/                    # language decided for the whole recording
chatnotes run talk.mp3 --lang zh --vocab words.txt      # your names and terms, one per line
chatnotes run talk.mp3 --speakers 2                     # when you know how many
chatnotes run talk.mp3 --minutes                        # also write minutes (LLM)

chatnotes label notes/                                  # http://127.0.0.1:8765 — label who spoke, fix text
chatnotes eval notes/talk                               # speakers and text against your labels
```

As a library:

```python
from chatnotes import audio
from chatnotes.diarize import Diarizer

x = audio.load("talk.mp3")
d = Diarizer("~/chatnotes-models", procs=8)
turns, n = d(x)          # [[start, end, "A"], ...], number of speakers
d.close()
```

## Limits

- Two voices that sound alike (same sex and age, similar speech) are hard to tell apart for any voice-embedding
  model; someone who speaks for only a few seconds may be counted as another speaker.
- Overlapping speech gets one speaker.
- The proofreading prompts are Chinese; for other languages use `--no-proofread`.
- Quality follows the recording: a microphone close to the speakers matters more than anything here.

## License

Apache-2.0. The models are not included and keep their own licenses: Whisper (MIT), pyannote segmentation-3.0 (MIT),
3D-Speaker CAM++ (Apache-2.0), and the LLM you choose.

---

## 中文说明

chatnotes 把对话录音（会议、访谈、播客、闲聊）整理成带说话人的文字记录，**主要面向普通话**。

- **识别**：整段录音只判断一次语言（避免安静或含糊的片段被识别成英文、韩文、俄文）；检测 Whisper 的固定幻觉句（"请不吝点赞……""中文字幕 xxx"），用保守参数重识别，仍是幻觉就删除。
- **全文校对**：大模型通读全文，结合人名术语表、每约 10 分钟一段的领域词表和前后文，改正同音字、近音字和专有名词；每处修改单独检查——两个识别结果相同的地方只允许同音换字，保留方言和说话人的习惯用语，拒绝整句重写和凭空加字；修改过的句子标 🖊️ 并保留原识别；支持个人词库。
- **说话人区分（两遍画像法）**：先整段学习每个声音的特点（声纹 + 音高、音域、响度、语调变化），判断有几个人，再逐秒判断是谁；多进程并行。
- **标注网页**：跟随播放、按说话人着色、点击暂停、数字键标注、就地改正文字；`chatnotes eval` 用标注评估效果。

安装和使用见上文。欢迎提 issue 和 PR。
