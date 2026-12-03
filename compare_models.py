#!/usr/bin/env python3
"""compare_models: does an Indian-built speech model avoid Whisper's Hindi token cost?

One clip at a time on the same Hindi FLEURS clips, for each of:
  whisper     openai/whisper-large-v3-turbo (writes text token by token)
  ic-ctc      ai4bharat/indic-conformer-600m-multilingual, CTC decoding (no token-by-token loop)
  ic-rnnt     the same model, RNNT decoding
  itx         bodhan-ai/indic-transcribe-core (Canary-style, writes token by token)

The two non-Whisper models are gated: accept their terms on Hugging Face and run
`hf auth login` first. Reports throughput, latency, WER, the device actually used
(from nvidia-smi), and for token-by-token models, text tokens per second of audio.
"""
import argparse, csv, io, json, os, statistics, sys, tempfile, time
from pathlib import Path

import numpy as np

import bench

SR = 16000


def build(name, a):
    import torch
    dev = f"cuda:{a.gpu}"
    if name == "whisper":
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        proc = AutoProcessor.from_pretrained("openai/whisper-large-v3-turbo")
        m = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float16,
                                                      attn_implementation="sdpa").to(dev).eval()

        @torch.inference_mode()
        def run(clip):
            f = proc([clip], sampling_rate=SR, return_tensors="pt").input_features.to(dev, torch.float16)
            ids = m.generate(f, language="hi", task="transcribe", max_new_tokens=440)
            torch.cuda.synchronize(dev)
            return proc.batch_decode(ids, skip_special_tokens=True)[0]
        count = lambda t: len(proc.tokenizer(t, add_special_tokens=False).input_ids)
        return run, count

    if name in ("ic-ctc", "ic-rnnt"):
        from transformers import AutoModel
        m = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True)
        mode = name.split("-")[1]
        try:
            m = m.to(dev)
        except Exception:
            pass

        @torch.inference_mode()
        def run(clip):
            wav = torch.from_numpy(clip).unsqueeze(0)
            out = m(wav, "hi", mode)
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev)
            return out if isinstance(out, str) else str(out)
        return run, None

    if name == "itx":
        from huggingface_hub import snapshot_download
        import soundfile as sf
        d = snapshot_download("bodhan-ai/indic-transcribe-core")
        sys.path.insert(0, d)
        from indic_transcribe import IndicTranscribe
        asr = IndicTranscribe.from_pretrained(d)
        for meth in ("to", "cuda"):
            try:
                asr = getattr(asr, meth)(dev) if meth == "to" else asr
                break
            except Exception:
                continue
        tmp = tempfile.mkdtemp()

        def run(clip):
            path = os.path.join(tmp, "c.wav")
            sf.write(path, clip, SR)
            out = asr(path, lang="hi")
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev)
            return out if isinstance(out, str) else str(out)
        tok = next((getattr(asr, t) for t in ("tokenizer", "tok") if hasattr(asr, t)), None)
        count = None
        if tok is not None:
            for fn in ("text_to_ids", "encode"):
                if hasattr(tok, fn):
                    count = lambda t, f=getattr(tok, fn): len(f(t))
                    break
        return run, count
    raise SystemExit(f"unknown model {name}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="whisper,ic-ctc,ic-rnnt", help="itx (Indic-Transcribe) is experimental: our wrapper produced garbled output")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--config", default="hi_in")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default="compare.csv")
    p.add_argument("--audio-dir")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    clips, refs = bench.get_audio(a)
    audio_s = sum(len(c) for c in clips) / SR
    for name in a.models.split(","):
        row = {"model": name, "clips": len(clips)}
        try:
            run, count = build(name, a)
            run(clips[0])  # warm-up
            sampler = bench.GpuSampler(a.gpu)
            sampler.start()
            hyps, lat = [], []
            t0 = time.perf_counter()
            for c in clips:
                s = time.perf_counter()
                hyps.append(run(c))
                lat.append(time.perf_counter() - s)
            wall = time.perf_counter() - t0
            sampler.stop.set()
            lat.sort()
            util = statistics.mean(sampler.util) if sampler.util else 0
            row.update(status="ok", audio_hours_per_gpu_hour=round(audio_s / wall, 1),
                       p50_s=round(statistics.median(lat), 3), p95_s=round(lat[int(0.95 * (len(lat) - 1))], 3),
                       wer_pct=round(100 * bench.wer(refs, hyps), 1) if any(refs) else "",
                       avg_gpu_util_pct=round(util, 1),
                       peak_gpu_mem_mib=int(max(sampler.mem)) if sampler.mem else "",
                       likely_device="GPU" if util > 5 else "CPU (check)",
                       text_tokens_per_audio_s=round(sum(count(h) for h in hyps) / audio_s, 2) if count else "")
            with open(f"tx_{name}.jsonl", "w") as f:
                for r_, h_ in zip(refs, hyps):
                    f.write(json.dumps({"ref": r_, "hyp": h_}, ensure_ascii=False) + "\n")
        except Exception as e:
            row.update(status="failed", error=f"{type(e).__name__}: {str(e)[:250]}")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        new = not Path(a.out).exists()
        fields = ["model", "clips", "status", "audio_hours_per_gpu_hour", "p50_s", "p95_s", "wer_pct",
                  "avg_gpu_util_pct", "peak_gpu_mem_mib", "likely_device", "text_tokens_per_audio_s", "error"]
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow(row)
        try:
            import torch, gc
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
