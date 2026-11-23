"""The rules that need no models: hallucination lines, the proofreading guard, the cutting of a recording."""
import numpy as np
from chatnotes import audio
from chatnotes.asr import hallu
from chatnotes.proofread import apply_guarded


def test_hallucination_lines():
    assert hallu("请不吝点赞 订阅 转发 打赏支持明镜与点点栏目")
    assert hallu("中文字幕 李宗盛")
    assert hallu("Subtitles by the Amara.org community")
    assert not hallu("我们看电影的时候中文字幕总是翻译得不好")       # a real sentence about subtitles
    assert not hallu("李宗盛的歌我很喜欢听，尤其是山丘")


def test_guard_same_sound_where_both_heard_the_same():
    # both recognisers heard 划债: only a same-sound change of characters passes
    assert apply_guarded("这两个都是划债的基础,", "这两个都是划债的基础", "这两个都是化债的基础,") == ("这两个都是化债的基础,", [])
    kept, why = apply_guarded("有两个先前的条件,", "有两个先前的条件", "有两个先决的条件,")
    assert kept == "有两个先前的条件," and why            # the speaker's own wording stays


def test_guard_dialect_and_added_words():
    kept, why = apply_guarded("谁跟你晓得,", "", "谁跟你讲的,")
    assert kept == "谁跟你晓得," and why
    kept, why = apply_guarded("官方和官方之间都是体面。", "", "官方和官方之间永远都是体面。")
    assert kept == "官方和官方之间都是体面。" and why


def test_guard_where_the_recognisers_differ():
    assert apply_guarded("肯定是零速亏了,", "肯定是零售亏了", "肯定是零售亏了,") == ("肯定是零售亏了,", [])


def test_pieces_cut_at_pauses():
    sr = audio.SR
    tone = lambda s: 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(s * sr)) / sr).astype(np.float32)
    quiet = lambda s: np.zeros(int(s * sr), np.float32)
    x = np.concatenate([quiet(1), tone(3), quiet(2), tone(4), quiet(1)])
    p = audio.pieces(x)
    assert len(p) == 2
    assert abs(p[0][0] - 0.8) < 0.1 and abs(p[1][0] - 5.8) < 0.1
