# StarkTTS

Local, open-source, high-naturalness Text-to-Speech engine powered by **Kokoro-82M (ONNX fp32)** — tailored for listening to the [AI System Design Interview Question Bank](https://github.com/ombharatiya/ai-system-design-guide/blob/main/00-interview-prep/01-question-bank.md) (193 questions, 25 sections) or any Markdown file / GitHub URL.

## Why Kokoro-82M ONNX?
- **Naturalness:** Consistently ranked at the top of open-source local TTS models for human-like cadence, phrasing, and intonation (Apache 2.0 license).
- **Hardware-friendly:** Runs cleanly on CPU (`i7-8550U`) with ~340 MB disk footprint and low RAM usage (streaming audio chunks to disk), avoiding heavy CUDA/PyTorch bloat.
- **Interview Prep Features:**
  - **Two-voice Interview Mode (default):** Interviewer (`am_michael`) asks the question and follow-ups; Candidate (`af_heart`) reads the sample answer.
  - **Active Recall Pause (`--think-pause`):** Adds a pause after each question so you can mentally outline your answer before hearing the model answer.
  - **Smart Markdown Cleaning:** Strips `mermaid` diagrams and URLs, converts Markdown tables into spoken sentences, expands shorthand (`Q1-Q10`, `200-500ms`, `$2/$10`, `100K`, `1M`, `->`), and chunks sentences safely.
  - **Resumable Chapter Export:** Generates one MP3 per section with ID3 metadata tags.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p models
curl -L -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx
curl -L -o models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin
```

The model files (~340 MB) are not in this repository — they are downloaded programs' data, fetched from the [kokoro-onnx releases](https://github.com/thewh1teagle/kokoro-onnx/releases) above. The sample question bank is likewise not bundled (it is the linked guide, fetched by the CLI with `-i <url>` or `-i <file>`); everything else runs from a checkout plus those two model files.

## Quick Start

```bash
cd StarkTTS

# 1. List all 25 sections and 193 questions
./tts.py list

# 2. Audition the top 5 natural English voices
./tts.py audition --play

# 3. Render specific questions (and play immediately)
./tts.py render --questions 1-5 --play

# 4. Render a single section by name or number
./tts.py render --section "RAG"
./tts.py render --section "Voice AI" --sample-answer-only --think-pause 4

# 5. Batch-render ALL chapters into output/chapters/ (skips already-rendered chapters)
./tts.py render --all-chapters

# 6. Render any other GitHub Markdown URL or local .md file
./tts.py render -i "https://github.com/ombharatiya/ai-system-design-guide/blob/main/00-interview-prep/02-answer-frameworks.md"
```

## Teaching delivery (`--teacher`, and StarkRapidStudy's default voices)

Naturalness turned out to be mostly about delivery, not the model (there is no newer official Kokoro English model than v1.0 — checked upstream):

- **Flowing prosody:** neighbouring sentences are grouped into one synthesis call (up to ~220 chars) so intonation carries across them, with a short breathing pause between groups. Isolating every sentence resets the melody each time and sounds robotic; so does slowing the voice down.
- **Natural speed:** Kokoro sounds most human at 1.0×. The slower, clearer *teaching* pace comes from the pauses (0.22 s after a sentence group in the teacher preset), not from stretching the voice.
- **Voices:** the preset default is `af_heart` (warm, expressive female), with `am_michael` (warm conversational male) as the alternative — the pair StarkRapidStudy offers per document. The older `af_bella` preset read as robotic by comparison.

`KokoroEngine.synthesize_teacher(text)` / `--teacher` apply this preset; `synthesize_text(..., group_chars=0)` reproduces the older one-sentence-per-call behaviour if you ever want it for comparison. Prosody helpers (`prosody_units`, `_split_sentences`) are unit-tested in `tests/test_engine.py`:
`.venv/bin/python -m pytest tests/test_engine.py -q` (with `PYTHONPATH=.` if not run from the checkout root).

## Useful Options

- `--voice <id>` — Main/candidate voice (default: `af_heart`). Supports blending: `af_heart:0.7+af_bella:0.3`.
- `--interviewer-voice <id>` — Interviewer voice in interview mode (default: `am_michael`).
- `--no-interview-mode` — Use a single narrator voice for everything.
- `--sample-answer-only` — Skip rubric bullets ("What interviewers look for", "Strong answer covers") and only read the Question, Sample Answer, and Follow-up.
- `--think-pause <seconds>` — Silence after each question (default: `1.5`, try `5` for active recall practice).
- `--speed <float>` — Playback speed (default: `1.0`, try `1.1` for faster review).
- `--format mp3|wav` — Output format (default: `mp3`).
- `./tts.py voices` — Show all 54 available voices.
