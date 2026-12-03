# asrpack

On one GPU, how should you serve a speech model: one copy, several copies packed together, or one copy with batching? And what does that look like for Hindi rather than English?

This repo has the scripts and the results from one RTX A6000 (48 GB), using Whisper models on the Hindi (`hi_in`) and English (`en_us`) test sets of [FLEURS](https://huggingface.co/datasets/google/fleurs).

## Results (2 Dec 2026, 440-token limit)

| Lang | Model | Setup | Audio-h per GPU-h | p50 (s) | p95 (s) | GPU util | Peak MiB | WER % | Text tokens per audio-s | Hit limit % |
|---|---|---|---|---|---|---|---|---|---|---|
| hi | large-v3-turbo | 1 copy | 24.0 | 0.474 | 0.78 | 37.8% | 2170 | 33.2 | 10.96 | 0.5 |
| hi | large-v3-turbo | batch 32 | 157.6 | 2.347 | 3.244 | 76.2% | 4132 | 32.7 | 10.92 | 0.4 |
| hi | large-v3-turbo | batch 64 | 168.9 | 4.246 | 5.49 | 80.7% | 6080 | 32.7 | 10.92 | 0.4 |
| hi | large-v3-turbo | 8 copies (MPS) | 86.0 | 1.069 | 1.77 | 92.9% | 16806 | 30.8* | 10.86 | 0.0 |
| hi | small | 1 copy | 8.7 | 1.063 | 3.451 | 23.5% | 992 | 82.6 | 14.32 | 14.0 |
| hi | small | batch 32 | 89.1 | 4.235 | 4.607 | 66.2% | 4460 | 82.1 | 14.31 | 13.7 |
| hi | small | batch 64 | 130.9 | 5.857 | 5.905 | 82.7% | 11728 | 82.5 | 14.42 | 14.1 |
| hi | small | 8 copies (MPS) | 47.1 | 1.525 | 5.029 | 78.4% | 7382 | 80.9* | 13.68 | 12.0 |
| en | large-v3-turbo | 1 copy | 67.6 | 0.137 | 0.193 | 44.6% | 2164 | 4.9 | 2.67 | 0.0 |
| en | large-v3-turbo | batch 32 | 209.5 | 1.44 | 1.53 | 77.0% | 4132 | 5.1 | 2.7 | 0.0 |
| en | small | 1 copy | 41.7 | 0.217 | 0.332 | 24.3% | 978 | 6.5 | 2.66 | 0.0 |
| en | small | batch 32 | 357.5 | 0.824 | 1.01 | 46.5% | 2938 | 6.7 | 2.7 | 0.0 |

\* MPS rows are scored on the first 100 clips only (one worker's share), so their WER isn't directly comparable.

## What it shows
- **Hindi costs about 4× the tokens.** Whisper writes about 4× as many text tokens per second of speech in Hindi as in English (turbo: 10.9 vs 2.7). It decodes one token at a time, so Hindi throughput is much lower.
- **Turbo beats small on Hindi.** It was both faster and far more accurate (33% vs 82% WER). whisper-small ran to the token limit on about 14% of Hindi clips.
- **Batching beats packing.** Batching one copy beat packing 8 copies, even with NVIDIA MPS: 158 vs 86 audio-hours per GPU-hour for turbo on Hindi.
- **GPU utilisation is a poor guide to work done.** The 8 copies kept the GPU 93% busy, yet batch 32 did nearly twice the work at 76%.

## Limits
- **Hardware:** one GPU.
- **Audio:** read speech, not telephone audio.
- **Models:** Whisper only. Models that don't decode token by token won't pay the same token cost.
- **Batching:** the batch runs assume requests are already waiting, and live traffic often won't give you that.
- **WER:** uses a simple normaliser, so treat it as rough.

## Round 4: live traffic and an Indian-built model (3 Dec 2026)

**Live traffic** (`livesim.py`): Hindi clips sent to whisper-large-v3-turbo at random (Poisson) arrival times, 45 s per rate, with a 3 s p95 latency budget.

| Setup | Highest rate within budget | p50 / p95 at that rate | Above that |
|---|---|---|---|
| One copy, batcher (100 ms wait, max 32) | 8 req/s | 1.68 / 2.70 s | Slows gradually; every request still finishes |
| 8 copies with MPS | 8 req/s | 1.30 / 2.51 s | Collapses (p95 36 s at 16 req/s) |

Waits longer than 100 ms only added latency.

**IndicConformer** (`compare_models.py`): `ai4bharat/indic-conformer-600m-multilingual` (gated on Hugging Face), the same 200 Hindi clips, one clip at a time.

| Model | Runtime | Audio-h per GPU-h | p50 / p95 | Notes |
|---|---|---|---|---|
| whisper-large-v3-turbo | PyTorch fp16, GPU | 23.8 | 0.48 / 0.78 s | WER 33.2% |
| IndicConformer, CTC | ONNX Runtime, GPU | 119.4 | 0.10 / 0.105 s | nvidia-smi 13.9% busy |
| IndicConformer, CTC | ONNX Runtime, CPU only | 26.1 | 0.43 / 0.78 s | |
| IndicConformer, RNNT | ONNX Runtime, CPU only | 13.8 | 0.82 / 1.37 s | CTC and RNNT outputs differ on 115 of 200 clips |

We don't compare IndicConformer's accuracy, because we couldn't confirm what it was trained on. Its WER on this set was 11.7%. We didn't try batching it.

For the GPU run, ONNX Runtime needs CUDA 12 cuDNN and cuBLAS:
```bash
pip install nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12
export LD_LIBRARY_PATH=$(python3 -c "import os,nvidia;b=os.path.dirname(nvidia.__path__[0]+'/x');print(':'.join(f'{b}/{p}/lib' for p in ['cudnn','cublas','cuda_runtime','cufft']))"):$LD_LIBRARY_PATH
python3 compare_models.py --models whisper,ic-ctc,ic-rnnt --out compare.csv
```
Unset `LD_LIBRARY_PATH` afterwards, before using other CUDA tools.

All runs used one RTX A6000 and FLEURS read speech (not phone audio). Each setup ran once.

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers huggingface_hub pyarrow soundfile numpy
python3 bench.py --workers 1 --n 10 --out smoke.csv     # about 2 minutes
CUDA_VISIBLE_DEVICES=0 bash run_v3.sh                   # the table above
```
Earlier rounds used a 128-token limit. That limit cut off about half the Hindi transcripts, so only the 440-token results are reported here.

`bench.py --help` lists all options, including `--audio-dir` for your own 16 kHz WAV files and `--dry-run` to test the plumbing without a GPU.

## Licence
MIT
