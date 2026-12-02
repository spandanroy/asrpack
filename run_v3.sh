#!/usr/bin/env bash
# Round 3: honest numbers with the token cap lifted to 440, plus an English control for tokens per second of speech.
set -u
OUT=results_v3.csv
T=440
for MODEL in openai/whisper-large-v3-turbo openai/whisper-small; do
  TAG=$(basename "$MODEL")
  python3 bench.py --model "$MODEL" --batch 1  --n 200 --max-new-tokens $T --out $OUT --save-transcripts "tx3_${TAG}_hi_b1.jsonl"
  python3 bench.py --model "$MODEL" --batch 32 --n 256 --max-new-tokens $T --out $OUT
  python3 bench.py --model "$MODEL" --batch 64 --n 256 --max-new-tokens $T --out $OUT
done
# English control (same models, same clip count)
for MODEL in openai/whisper-large-v3-turbo openai/whisper-small; do
  python3 bench.py --model "$MODEL" --config en_us --lang en --batch 1  --n 200 --max-new-tokens $T --out $OUT
  python3 bench.py --model "$MODEL" --config en_us --lang en --batch 32 --n 256 --max-new-tokens $T --out $OUT
done
# Best packing setup with MPS, uncapped
export CUDA_MPS_PIPE_DIRECTORY=$PWD/mps_pipe CUDA_MPS_LOG_DIRECTORY=$PWD/mps_log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then
  for MODEL in openai/whisper-large-v3-turbo openai/whisper-small; do
    python3 bench.py --model "$MODEL" --workers 8 --n 100 --max-new-tokens $T --label mps --out $OUT
  done
  echo quit | nvidia-cuda-mps-control
fi
python3 summary.py $OUT
