#!/usr/bin/env python3
"""asrpack: one GPU, one speech model. Run one copy, pack several, or batch.

Measures, for each setup:
  - throughput: hours of audio transcribed per hour of GPU time
  - latency per request (p50, p95)
  - average GPU utilisation and peak GPU memory (from nvidia-smi)

Setups:
  --workers W --batch 1   W separate processes, each with its own model copy ("packing")
  --workers 1 --batch B   one process, B utterances per forward pass ("batching")

Audio: Hindi test set of FLEURS (google/fleurs, hi_in) by default, or any folder
of 16 kHz mono .wav files with --audio-dir.

--dry-run replaces the model with a sleep so the plumbing can be checked without a GPU.
"""
import argparse, csv, io, json, multiprocessing as mp, os, statistics, subprocess, sys, threading, time
from pathlib import Path

import numpy as np

SR = 16000


# ---------- audio ----------
def load_fleurs(config, n):
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    import soundfile as sf
    api = HfApi()
    path, rev = None, None
    for revision in (None, "refs/convert/parquet"):
        try:
            files = api.list_repo_files("google/fleurs", repo_type="dataset", revision=revision)
        except Exception:
            continue
        cands = [f for f in files if f.endswith(".parquet") and config in f and "test" in f]
        if cands:
            path, rev = sorted(cands)[0], revision
            break
    if not path:
        sys.exit(f"Could not find a {config} test parquet in google/fleurs. Use --audio-dir instead.")
    local = hf_hub_download("google/fleurs", path, repo_type="dataset", revision=rev)
    table = pq.read_table(local)
    col = "audio" if "audio" in table.column_names else table.column_names[0]
    rcol = next((c for c in ("transcription", "raw_transcription", "sentence", "text") if c in table.column_names), None)
    refs_all = table.column(rcol).to_pylist() if rcol else [""] * table.num_rows
    out, refs = [], []
    for item, ref in zip(table.column(col).to_pylist(), refs_all):
        if len(out) >= n:
            break
        refs.append(ref or "")
        data, sr = sf.read(io.BytesIO(item["bytes"]), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SR:
            idx = np.linspace(0, len(data) - 1, int(len(data) * SR / sr))
            data = np.interp(idx, np.arange(len(data)), data).astype("float32")
        out.append(data)
    return out, refs


def load_dir(d, n):
    import soundfile as sf
    out = []
    for p in sorted(Path(d).glob("*.wav"))[:n]:
        data, sr = sf.read(p, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SR:
            sys.exit(f"{p} is {sr} Hz; please give 16 kHz audio.")
        out.append(data)
    if not out:
        sys.exit(f"No .wav files in {d}")
    return out, [""] * len(out)


def get_audio(a):
    if a.dry_run:
        rng = np.random.default_rng(0)
        return [np.zeros(int(SR * rng.uniform(5, 15)), dtype="float32") for _ in range(a.n)], ["x"] * a.n
    CACHE = Path(f"audio_cache_{a.config}.npz")
    if CACHE.exists() and not a.audio_dir:
        z = np.load(CACHE, allow_pickle=True)
        clips = list(z["clips"])
        refs = list(z["refs"]) if "refs" in z.files else []
        if refs and len(clips) >= a.n:  # old caches without references are rebuilt
            return clips[: a.n], refs[: a.n]
    clips, refs = load_dir(a.audio_dir, a.n) if a.audio_dir else load_fleurs(a.config, max(a.n, 400))
    if not a.audio_dir:
        np.savez(CACHE, clips=np.array(clips, dtype=object), refs=np.array(refs, dtype=object))
    return clips[: a.n], refs[: a.n]


PUNCT = str.maketrans({c: " " for c in ".,?!;:\"'()[]{}-–—।॥|"})


def norm(t):
    return t.lower().translate(PUNCT).split()


def wer(refs, hyps):
    errs = words = 0
    for r, h in zip(refs, hyps):
        r, h = norm(r), norm(h)
        d = list(range(len(h) + 1))
        for i in range(1, len(r) + 1):
            prev, d[0] = d[0], i
            for j in range(1, len(h) + 1):
                cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
                prev, d[j] = d[j], cur
        errs += d[len(h)]
        words += len(r)
    return errs / words if words else None


# ---------- GPU sampling ----------
class GpuSampler(threading.Thread):
    def __init__(self, gpu, every=0.5, dry=False):
        super().__init__(daemon=True)
        self.gpu, self.every, self.dry = gpu, every, dry
        self.util, self.mem = [], []
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            if not self.dry:
                try:
                    out = subprocess.run(
                        ["nvidia-smi", "-i", str(self.gpu), "--query-gpu=utilization.gpu,memory.used",
                         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
                    u, m = [float(x) for x in out.strip().split(",")[:2]]
                    self.util.append(u)
                    self.mem.append(m)
                except Exception:
                    pass
            time.sleep(self.every)


# ---------- worker ----------
def worker(rank, a, clips, barrier, q):
    try:
        if a.dry_run:
            def transcribe(batch):
                time.sleep(0.05 + 0.01 * sum(len(x) for x in batch) / SR / max(1, len(batch)))
                return ["x"] * len(batch), [False] * len(batch), [10] * len(batch)
        else:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
            dev = f"cuda:{a.gpu}"
            proc = AutoProcessor.from_pretrained(a.model)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                a.model, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()

            @torch.inference_mode()
            def transcribe(batch):
                feats = proc(batch, sampling_rate=SR, return_tensors="pt").input_features.to(dev, torch.float16)
                ids = model.generate(feats, language=a.lang, task="transcribe", max_new_tokens=a.max_new_tokens)
                torch.cuda.synchronize(dev)
                special = set(proc.tokenizer.all_special_ids)
                ntok = [sum(1 for t in row.tolist() if t not in special) for row in ids]
                cut = [n >= a.max_new_tokens - 1 for n in ntok]  # text tokens reached the cap
                return proc.batch_decode(ids, skip_special_tokens=True), cut, ntok

            transcribe([clips[0]])  # warm-up, not timed
        barrier.wait()
        lat, texts, hyps, cut, toks = [], 0, [], 0, 0
        t0 = time.perf_counter()
        for i in range(0, len(clips), a.batch):
            batch = clips[i:i + a.batch]
            s = time.perf_counter()
            out, trunc, ntok = transcribe(batch)
            toks += sum(ntok)
            dt = time.perf_counter() - s
            lat += [dt] * len(batch)
            texts += sum(1 for t in out if t.strip())
            cut += sum(trunc)
            if rank == 0:
                hyps += out
        q.put({"rank": rank, "lat": lat, "wall": time.perf_counter() - t0,
               "audio_s": sum(len(x) for x in clips) / SR, "nonempty": texts, "n": len(clips),
               "hyps": hyps, "cut": cut, "toks": toks})
    except Exception as e:  # report OOM and other failures instead of hanging
        try:
            barrier.abort()
        except Exception:
            pass
        q.put({"rank": rank, "error": f"{type(e).__name__}: {str(e)[:300]}"})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="openai/whisper-small")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--n", type=int, default=200, help="utterances per worker")
    p.add_argument("--config", default="hi_in", help="FLEURS language config")
    p.add_argument("--lang", default="hi")
    p.add_argument("--audio-dir")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=440)
    p.add_argument("--price", type=float, default=0, help="cost per GPU-hour, for the cost column")
    p.add_argument("--out", default="results.csv")
    p.add_argument("--save-transcripts", help="write rank-0 ref/hyp pairs as JSON lines")
    p.add_argument("--label", default="", help="tag for this run, e.g. mps")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    clips, refs = get_audio(a)
    ctx = mp.get_context("spawn")
    barrier, q = ctx.Barrier(a.workers + 1), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, a, clips, barrier, q)) for r in range(a.workers)]
    for pr in procs:
        pr.start()
    sampler = GpuSampler(a.gpu, dry=a.dry_run)
    try:
        barrier.wait(timeout=1800)  # all models loaded and warmed up
    except Exception:
        pass
    sampler.start()
    t0 = time.perf_counter()
    res = [q.get() for _ in procs]
    wall = time.perf_counter() - t0
    sampler.stop.set()
    for pr in procs:
        pr.join()

    errors = [r["error"] for r in res if "error" in r]
    row = {"lang": a.config, "max_new_tokens": a.max_new_tokens, "model": a.model, "workers": a.workers, "batch": a.batch, "label": a.label, "utterances": a.workers * a.n}
    if errors:
        row.update(status="failed", error=errors[0])
    else:
        lat = sorted(x for r in res for x in r["lat"])
        audio_s = sum(r["audio_s"] for r in res)
        aph = audio_s / wall  # audio-seconds per wall-second = audio-hours per GPU-hour
        row.update(
            status="ok",
            audio_hours_per_gpu_hour=round(aph, 1),
            p50_latency_s=round(statistics.median(lat), 3),
            p95_latency_s=round(lat[int(0.95 * (len(lat) - 1))], 3),
            avg_gpu_util_pct=round(statistics.mean(sampler.util), 1) if sampler.util else "",
            peak_gpu_mem_mib=int(max(sampler.mem)) if sampler.mem else "",
            nonempty_transcripts=sum(r["nonempty"] for r in res),
            text_tokens_per_audio_s=round(sum(r["toks"] for r in res) / audio_s, 2),
            hit_token_limit_pct=round(100 * sum(r["cut"] for r in res) / sum(r["n"] for r in res), 1),
            wer_pct=(lambda w: round(100 * w, 1) if w is not None else "")(
                wer(refs, next(r["hyps"] for r in res if r["rank"] == 0)) if any(refs) else None),
            cost_per_audio_hour=round(a.price / aph, 2) if a.price and aph else "",
        )
    new = not Path(a.out).exists()
    fields = ["lang", "max_new_tokens", "model", "workers", "batch", "label", "utterances", "status", "audio_hours_per_gpu_hour",
              "p50_latency_s", "p95_latency_s", "avg_gpu_util_pct", "peak_gpu_mem_mib",
              "nonempty_transcripts", "text_tokens_per_audio_s", "hit_token_limit_pct", "wer_pct", "cost_per_audio_hour", "error"]
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)
    if not errors and a.save_transcripts:
        with open(a.save_transcripts, "w") as f:
            for r_, h_ in zip(refs, next(r["hyps"] for r in res if r["rank"] == 0)):
                f.write(json.dumps({"ref": r_, "hyp": h_}, ensure_ascii=False) + "\n")
    print(json.dumps(row))
    return row


if __name__ == "__main__":
    main()
