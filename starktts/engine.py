"""Kokoro-82M ONNX TTS synthesis engine with streaming disk output and voice blending.

Delivery matters as much as the voice: text is synthesized sentence by sentence
(so Kokoro gets clean sentence-final intonation instead of mid-chunk resets),
with short breathing pauses between sentences and a slightly slower pace in
the teaching preset. The older behaviour — big chunks concatenated with no
added pause — rushed through material at ~170 words a minute.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

from .markdown_cleaner import SpeechSegment, chunk_text

# Teaching preset: a crisp, clearly enunciated voice at an unhurried pace,
# with longer pauses so key points land before the next one starts.
TEACHER_VOICE = "af_heart"  # warm, expressive female; use "am_michael" via synthesize_teacher(voice=...) for the warm male option
TEACHER_SPEED = 1.0  # Kokoro sounds most natural at 1.0; the slower teaching pace comes from the pauses
TEACHER_SENTENCE_PAUSE = 0.22
TEACHER_CLAUSE_PAUSE = 0.08

_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "approx", "dept", "est", "inc", "corp", "etc", "e.g", "i.e", "u.s", "u.k"}


def _split_sentences(text: str) -> list[str]:
    """Sentence boundaries that keep abbreviations (U.S., e.g.) and decimals intact."""
    sentences: list[str] = []
    start = 0
    for match in re.finditer(r"[.!?]+[\"'”’)\]]*\s+", text):
        before = text[start:match.start()].rstrip()
        word = re.search(r"([A-Za-z][A-Za-z.]*)$", before)
        if word and word.group(1).lower().rstrip(".") in _ABBREVIATIONS:
            continue
        sentences.append(text[start:match.start() + 1].strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return [s for s in sentences if s]


def _wrap_words(text: str, max_chars: int) -> list[str]:
    pieces, current = [], ""
    for word in text.split():
        if len(word) > max_chars:  # pathological: hard-split the word itself
            if current:
                pieces.append(current)
            pieces.extend(word[i:i + max_chars] for i in range(0, len(word), max_chars))
            current = ""
        elif len(current) + len(word) + 1 <= max_chars:
            current = f"{current} {word}".strip()
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def prosody_units(
    text: str,
    *,
    max_chars: int = 380,
    sentence_pause: float = 0.16,
    clause_pause: float = 0.07,
    group_chars: int = 220,
) -> list[tuple[str, float]]:
    """(text, pause_after_seconds) units, each short enough for one Kokoro call.

    Neighbouring sentences are grouped into one call (up to ``group_chars``) so
    intonation flows across them the way it does in natural speech — isolating
    every sentence resets the melody each time and sounds robotic. Only
    over-long sentences fall back to clause-sized pieces, with a shorter pause.
    ``group_chars=0`` gives the older one-sentence-per-call behaviour.
    """
    units: list[tuple[str, float]] = []
    group = ""
    for sentence in _split_sentences(" ".join(text.split())):
        if len(sentence) > max_chars:
            if group:
                units.append((group, sentence_pause))
                group = ""
            clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sentence) if c.strip()]
            piece = ""
            for clause in clauses:  # a single clause can itself be over-long: wrap it on word boundaries
                pieces = [clause] if len(clause) <= max_chars else _wrap_words(clause, max_chars)
                for bit in pieces:
                    if len(piece) + len(bit) + 1 <= max_chars:
                        piece = f"{piece} {bit}".strip()
                    else:
                        if piece:
                            units.append((piece, clause_pause))
                        piece = bit
            if piece:
                units.append((piece, sentence_pause))
            continue
        if group and (group_chars <= 0 or len(group) + len(sentence) + 1 > group_chars):
            units.append((group, sentence_pause))
            group = sentence
        else:
            group = f"{group} {sentence}".strip()
    if group:
        units.append((group, sentence_pause))
    return units


def _trim_pad(samples: np.ndarray, rate: int, max_pad: float = 0.12) -> np.ndarray:
    """Cap the silent padding Kokoro leaves at a unit's edges, so inserted pauses stay predictable."""
    loud = np.flatnonzero(np.abs(samples) > 0.002)
    if len(loud) == 0:
        return samples
    keep = int(rate * max_pad)
    start = max(0, loud[0] - keep)
    stop = min(len(samples), loud[-1] + keep + 1)
    return samples[start:stop]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "kokoro-v1.0.onnx"
DEFAULT_VOICES_PATH = Path(__file__).resolve().parent.parent / "models" / "voices-v1.0.bin"

RECOMMENDED_VOICES: dict[str, str] = {
    "af_heart": "American Female — Warm, expressive, #1 ranked for natural narration (default; the teaching voice)",
    "af_bella": "American Female — Crisp, clear, conversational",
    "af_nicole": "American Female — Calm, smooth, podcast-style",
    "af_sarah": "American Female — Clear, neutral, articulate",
    "am_michael": "American Male — Deep, confident, great interviewer/narrator voice",
    "am_fenrir": "American Male — Expressive, energetic, engaging",
    "am_adam": "American Male — Steady, authoritative",
    "bf_emma": "British Female — Polished, natural, BBC-like narration",
    "bf_isabella": "British Female — Warm, clear",
    "bm_george": "British Male — Classic documentary narrator",
    "bm_fable": "British Male — Expressive storytelling tone",
}


class KokoroEngine:
    """Wrapper around kokoro-onnx supporting multi-role narration and low-RAM rendering."""

    SAMPLE_RATE = 24000

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        voices_path: Path = DEFAULT_VOICES_PATH,
    ) -> None:
        if not model_path.exists() or not voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro model files not found at {model_path} / {voices_path}."
            )
        self.kokoro = Kokoro(str(model_path), str(voices_path))
        self._available_voices = sorted(self.kokoro.get_voices())

    @property
    def available_voices(self) -> list[str]:
        return self._available_voices

    def _resolve_voice(self, voice_spec: str) -> tuple[str | np.ndarray, str]:
        """Resolve a voice name or blend spec (e.g. 'af_heart:0.7+af_bella:0.3') and language."""
        if "+" not in voice_spec:
            voice_name = voice_spec.strip()
            if voice_name not in self._available_voices:
                raise ValueError(
                    f"Unknown voice '{voice_name}'. Available: {', '.join(self._available_voices)}"
                )
            lang = "en-gb" if voice_name.startswith(("bf_", "bm_")) else "en-us"
            return voice_name, lang

        # Weighted voice blend
        parts = [p.strip() for p in voice_spec.split("+") if p.strip()]
        blended: np.ndarray | None = None
        total_weight = 0.0
        primary_voice = ""
        for idx, part in enumerate(parts):
            if ":" in part:
                name, w_str = part.split(":", 1)
                weight = float(w_str)
            else:
                name, weight = part, 1.0
            name = name.strip()
            if idx == 0:
                primary_voice = name
            style = self.kokoro.get_voice_style(name)
            blended = style * weight if blended is None else blended + style * weight
            total_weight += weight

        assert blended is not None and total_weight > 0
        blended = blended / total_weight
        lang = "en-gb" if primary_voice.startswith(("bf_", "bm_")) else "en-us"
        return blended, lang

    def _speak_unit(self, unit: str, resolved_voice, lang: str, speed: float) -> np.ndarray:
        samples, _sr = self.kokoro.create(unit, voice=resolved_voice, speed=speed, lang=lang)
        return _trim_pad(samples.astype(np.float32), self.SAMPLE_RATE)

    def synthesize_text(
        self,
        text: str,
        voice: str = "af_heart",
        speed: float = 1.0,
        *,
        sentence_pause: float = 0.16,
        clause_pause: float = 0.07,
        group_chars: int = 220,
    ) -> np.ndarray:
        """Synthesize a string into float32 mono PCM at 24kHz, in flowing sentence groups with breathing pauses."""
        resolved_voice, lang = self._resolve_voice(voice)
        pieces: list[np.ndarray] = []
        for unit, pause in prosody_units(text, sentence_pause=sentence_pause, clause_pause=clause_pause, group_chars=group_chars):
            pieces.append(self._speak_unit(unit, resolved_voice, lang, speed))
            if pause > 0:
                pieces.append(np.zeros(int(self.SAMPLE_RATE * pause), dtype=np.float32))
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        return _trim_pad(np.concatenate(pieces), self.SAMPLE_RATE)

    def synthesize_teacher(self, text: str, voice: str = TEACHER_VOICE) -> np.ndarray:
        """Teaching delivery: clear voice, unhurried pace, pauses that let key points land."""
        return self.synthesize_text(
            text,
            voice=voice,
            speed=TEACHER_SPEED,
            sentence_pause=TEACHER_SENTENCE_PAUSE,
            clause_pause=TEACHER_CLAUSE_PAUSE,
        )

    def render_segments(
        self,
        segments: list[SpeechSegment],
        output_path: Path,
        role_voices: dict[str, str] | None = None,
        speed: float = 1.0,
        *,
        sentence_pause: float = 0.16,
        clause_pause: float = 0.07,
        group_chars: int = 220,
        title: str | None = None,
        artist: str = "StarkTTS (Kokoro-82M)",
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> float:
        """Render SpeechSegments to an MP3 or WAV file, streaming chunks to disk for low RAM usage.

        Returns the total audio duration in seconds.
        """
        voices = {
            "narrator": "af_heart",
            "interviewer": "am_michael",
            "candidate": "af_heart",
        }
        if role_voices:
            voices.update(role_voices)

        # Pre-resolve all needed voices
        resolved: dict[str, tuple[str | np.ndarray, str]] = {}
        for role, spec in voices.items():
            resolved[role] = self._resolve_voice(spec)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        want_mp3 = output_path.suffix.lower() == ".mp3"

        total_samples = 0
        total_segments = len(segments)

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "render.wav" if want_mp3 else output_path
            with sf.SoundFile(
                str(wav_path),
                mode="w",
                samplerate=self.SAMPLE_RATE,
                channels=1,
                subtype="PCM_16",
            ) as wav_file:
                for idx, seg in enumerate(segments, start=1):
                    if progress_cb:
                        progress_cb(idx, total_segments, seg.text[:65])

                    voice_obj, lang = resolved.get(seg.role, resolved["narrator"])
                    units = prosody_units(seg.text, sentence_pause=sentence_pause, clause_pause=clause_pause, group_chars=group_chars)
                    for pos, (unit, pause) in enumerate(units):
                        if not unit.strip():
                            continue
                        samples = self._speak_unit(unit, voice_obj, lang, speed)
                        wav_file.write(samples)
                        total_samples += len(samples)
                        if pos < len(units) - 1 and pause > 0:  # the segment's own pause_after follows at the end
                            pad = np.zeros(int(self.SAMPLE_RATE * pause), dtype=np.float32)
                            wav_file.write(pad)
                            total_samples += len(pad)

                    # Trailing silence pause
                    if seg.pause_after > 0:
                        pad = np.zeros(int(self.SAMPLE_RATE * seg.pause_after), dtype=np.float32)
                        wav_file.write(pad)
                        total_samples += len(pad)

            if want_mp3:
                _encode_mp3(wav_path, output_path, title=title, artist=artist)

        return total_samples / self.SAMPLE_RATE


def _encode_mp3(
    wav_path: Path,
    mp3_path: Path,
    title: str | None = None,
    artist: str | None = None,
) -> None:
    """Convert WAV to high-quality VBR MP3 using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to encode MP3 files.")

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "2",
    ]
    if title:
        cmd.extend(["-metadata", f"title={title}"])
    if artist:
        cmd.extend(["-metadata", f"artist={artist}"])
    cmd.append(str(mp3_path))

    subprocess.run(cmd, check=True)
