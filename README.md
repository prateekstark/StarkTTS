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

## Teaching delivery (`--teacher`, and StarkRapidStudy's default voice)

For lessons, narration is synthesized **sentence by sentence** instead of in long concatenated chunks — Kokoro gets clean sentence-final intonation, short breathing pauses land between sentences, and over-long sentences fall back to clauses with shorter pauses. The teaching preset (`KokoroEngine.synthesize_teacher`, or `--teacher` on render) uses the clearest voice at an unhurried pace:

- voice `af_bella` (crisp enunciation) instead of the expressive `af_heart`
- speed `0.92` (~150 words/minute instead of ~170)
- pauses: 0.22 s after each sentence, 0.08 s between clauses of an over-long sentence

Measured on the same paragraph: baseline `af_heart` at 1.0× ran 18.6 s with rushed joins; teaching delivery runs 20.2 s with a pause at every sentence boundary. There is no newer official Kokoro English model than v1.0 (checked upstream), so naturalness gains come from delivery, not new weights. StarkRapidStudy uses this preset by default (`STARKTTS_VOICE` overrides the voice; recordings are keyed by delivery version so old audio is re-recorded, not reused).

Prosody helpers (`prosody_units`, `_split_sentences`) are unit-tested in `tests/test_engine.py` — run them with any environment that has `kokoro-onnx` installed:
`PYTHONPATH=. .venv/bin/python -m pytest tests/test_engine.py -q`

## Useful Options

- `--voice <id>` — Main/candidate voice (default: `af_heart`). Supports blending: `af_heart:0.7+af_bella:0.3`.
- `--interviewer-voice <id>` — Interviewer voice in interview mode (default: `am_michael`).
- `--no-interview-mode` — Use a single narrator voice for everything.
- `--sample-answer-only` — Skip rubric bullets ("What interviewers look for", "Strong answer covers") and only read the Question, Sample Answer, and Follow-up.
- `--think-pause <seconds>` — Silence after each question (default: `1.5`, try `5` for active recall practice).
- `--speed <float>` — Playback speed (default: `1.0`, try `1.1` for faster review).
- `--format mp3|wav` — Output format (default: `mp3`).
- `./tts.py voices` — Show all 54 available voices.
