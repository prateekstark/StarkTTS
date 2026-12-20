"""Prosody unit tests: sentence splitting, pauses and the teaching preset (no model needed)."""

import numpy as np

from starktts.engine import (
    TEACHER_CLAUSE_PAUSE,
    TEACHER_SENTENCE_PAUSE,
    TEACHER_SPEED,
    TEACHER_VOICE,
    KokoroEngine,
    prosody_units,
)


def test_sentences_keep_abbreviations_and_decimals_together():
    text = "The U.S. monsoon arrived. It brought 3.5 inches of rain, e.g. in Kerala. Done!"
    assert [u for u, _ in prosody_units(text, group_chars=0)] == [
        "The U.S. monsoon arrived.",
        "It brought 3.5 inches of rain, e.g. in Kerala.",
        "Done!",
    ]


def test_pauses_are_longer_after_sentences_than_clauses():
    units = prosody_units("One sentence. Two sentence.", sentence_pause=0.22, clause_pause=0.08, group_chars=0)
    assert [p for _, p in units] == [0.22, 0.22]
    long = "word " * 5 + ", with a clause, " + "another clause " * 30 + "end."
    units = prosody_units(long, max_chars=120, sentence_pause=0.22, clause_pause=0.08)
    assert len(units) > 1
    assert all(len(u) <= 120 for u, _ in units)
    assert units[-1][1] == 0.22  # the sentence-final unit pauses longest


class _FakeKokoro:
    """One second of tone per call, with padded silence at the edges."""

    def __init__(self):
        self.calls = []

    def get_voices(self):
        return ["af_bella", "af_heart"]

    def get_voice_style(self, name):
        return np.ones(4, dtype=np.float32)

    def create(self, text, voice=None, speed=1.0, lang="en-us"):
        self.calls.append((text, voice, speed))
        tone = np.full(24000, 0.5, dtype=np.float32)
        return np.concatenate([np.zeros(12000, np.float32), tone, np.zeros(12000, np.float32)]), 24000


def _engine():
    engine = KokoroEngine.__new__(KokoroEngine)
    engine.kokoro = _FakeKokoro()
    engine._available_voices = ["af_bella", "af_heart", "am_michael"]
    return engine


def test_synthesize_inserts_breathing_pauses_between_sentences():
    engine = _engine()
    audio = engine.synthesize_text("First sentence. Second sentence.", voice="af_bella", speed=1.0, group_chars=0)
    assert [c[0] for c in engine.kokoro.calls] == ["First sentence.", "Second sentence."]
    # 1s tone + 0.12s kept pad each side, twice, plus the 0.16s inserted pause between them.
    assert abs(len(audio) / 24000 - (2 * 1.24 + 0.16)) < 0.02


def test_teacher_preset_uses_clear_voice_natural_speed_and_long_pauses():
    engine = _engine()
    audio = engine.synthesize_teacher("First.")
    assert engine.kokoro.calls[0][1:] == (TEACHER_VOICE, TEACHER_SPEED)
    assert len(engine.kokoro.calls) == 1
    assert abs(len(audio) / 24000 - 1.24) < 0.02
    assert TEACHER_SPEED == 1.0 and TEACHER_SENTENCE_PAUSE > TEACHER_CLAUSE_PAUSE


def test_empty_text_is_empty_audio():
    assert len(_engine().synthesize_text("   ")) == 0
