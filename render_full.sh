#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p output/chapters

export PYTHONUNBUFFERED=1

echo "[$(date '+%F %T')] Starting full audiobook render (voice: af_heart, female)..."
nice -n 10 ./tts.py render \
  --all-chapters \
  --no-interview-mode \
  --voice af_heart \
  --speed 1.0 \
  --think-pause 1.5

echo "[$(date '+%F %T')] All chapters complete! Stitching full MP3..."
LIST_FILE="output/chapters/_concat_list.txt"
: > "$LIST_FILE"
for f in output/chapters/*.mp3; do
  printf "file '%s'\n" "$(realpath "$f")" >> "$LIST_FILE"
done

ffmpeg -y -loglevel error \
  -f concat -safe 0 -i "$LIST_FILE" \
  -c copy \
  -metadata title="AI System Design Interview Question Bank (Full)" \
  -metadata artist="StarkTTS (Kokoro-82M af_heart)" \
  output/01-question-bank-full.mp3

rm -f "$LIST_FILE"
echo "[$(date '+%F %T')] DONE! Full audio saved to: output/01-question-bank-full.mp3"
ls -lh output/01-question-bank-full.mp3
