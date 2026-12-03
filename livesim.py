#!/usr/bin/env python3
"""livesim: does batching still win when requests arrive one at a time, like live calls?

Requests (FLEURS clips) arrive at random (Poisson) at a fixed rate for --seconds.
Two ways to serve them on one GPU:
  batcher  one model copy; waits up to --max-wait-ms (or until --max-batch requests)
           and runs whatever has arrived as one batch
  copies   --workers model copies (use MPS for best results), each takes the next request

For each rate it reports end-to-end latency (arrival to transcript) and whether the
server kept up. Sweep rates to find the highest rate each setup sustains within a
p95 latency budget.

Example:
  python3 livesim.py --policy batcher --rates 2,4,8,12,16,20 --max-wait-ms 200
  python3 livesim.py --policy copies --workers 8 --rates 2,4,8,12
"""
import argparse, csv, json, multiprocessing as mp, queue, statistics, sys, threading, time
from pathlib import Path

import numpy as np

import bench  # same audio loading as the benchmark

SR = 16000


def load_transcriber(a):
    if a.dry_run:
        def tr(batch):
            time.sleep(0.12 + 0.012 * len(batch))
            return ["x"] * len(batch)
        return tr
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    dev = f"cuda:{a.gpu}"
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        a.model, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()

    @torch.inference_mode()
    def tr(batch):
        feats = proc(batch, sampling_rate=SR, return_tensors="pt").input_features.to(dev, torch.float16)
        ids = model.generate(feats, language=a.lang, task="transcribe", max_new_tokens=a.max_new_tokens)
        torch.cuda.synchronize(dev)
        return proc.batch_decode(ids, skip_special_tokens=True)
    return tr


def arrivals(rate, seconds, n_clips, seed):
    rng = np.random.default_rng(seed)
    t, out, i = 0.0, [], 0
    while True:
        t += rng.exponential(1 / rate)
        if t > seconds:
            return out
        out.append((t, i % n_clips))
        i += 1


def summarise(a, rate, lat, n_sent, wall, batches=None):
    lat = sorted(lat)
    done = len(lat)
    row = {"policy": a.policy, "workers": a.workers if a.policy == "copies" else 1,
           "max_wait_ms": a.max_wait_ms if a.policy == "batcher" else "",
           "max_batch": a.max_batch if a.policy == "batcher" else "",
           "rate_req_s": rate, "sent": n_sent, "done": done,
           "p50_s": round(statistics.median(lat), 3) if lat else "",
           "p95_s": round(lat[int(0.95 * (done - 1))], 3) if lat else "",
           "max_s": round(lat[-1], 3) if lat else "",
           "kept_up": "yes" if lat and done == n_sent and lat[int(0.95 * (done - 1))] < a.budget_s else "no",
           "avg_batch": round(statistics.mean(batches), 1) if batches else "",
           "wall_s": round(wall, 1)}
    return row


# ---------- batcher ----------
def run_batcher(a, clips, rate, tr):
    sched = arrivals(rate, a.seconds, len(clips), a.seed)
    q = queue.Queue()
    t0 = time.time() + 0.5

    def feeder():
        for at, idx in sched:
            d = t0 + at - time.time()
            if d > 0:
                time.sleep(d)
            q.put((t0 + at, idx))
        q.put(None)

    threading.Thread(target=feeder, daemon=True).start()
    lat, sizes, finished = [], [], False
    deadline = t0 + a.seconds + a.drain_s
    while not finished and time.time() < deadline:
        try:
            first = q.get(timeout=0.5)
        except queue.Empty:
            continue
        if first is None:
            break
        batch = [first]
        until = time.time() + a.max_wait_ms / 1000
        while len(batch) < a.max_batch:
            try:
                item = q.get(timeout=max(0, until - time.time()))
            except queue.Empty:
                break
            if item is None:
                finished = True
                break
            batch.append(item)
        tr([clips[i] for _, i in batch])
        now = time.time()
        lat += [now - at for at, _ in batch]
        sizes.append(len(batch))
    return summarise(a, rate, lat, len(sched), time.time() - t0, sizes)


# ---------- copies ----------
def copy_worker(a, clips, jobs, results, ready):
    try:
        tr = load_transcriber(a)
        tr([clips[0]])  # warm-up
        ready.put(1)
        while True:
            job = jobs.get()
            if job is None:
                return
            at, idx = job
            tr([clips[idx]])
            results.put(time.time() - at)
    except Exception as e:
        ready.put(f"{type(e).__name__}: {str(e)[:200]}")


def run_copies(a, clips, rates):
    ctx = mp.get_context("spawn")
    jobs, results, ready = ctx.Queue(), ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=copy_worker, args=(a, clips, jobs, results, ready)) for _ in range(a.workers)]
    for p in procs:
        p.start()
    for _ in procs:
        r = ready.get(timeout=1800)
        if r != 1:
            sys.exit(f"worker failed: {r}")
    rows = []
    for rate in rates:
        sched = arrivals(rate, a.seconds, len(clips), a.seed)
        t0 = time.time() + 0.5
        for at, idx in sched:
            d = t0 + at - time.time()
            if d > 0:
                time.sleep(d)
            jobs.put((t0 + at, idx))
        lat, deadline = [], t0 + a.seconds + a.drain_s
        while len(lat) < len(sched) and time.time() < deadline:
            try:
                lat.append(results.get(timeout=1))
            except queue.Empty:
                pass
        # throw away anything left so the next rate starts clean
        while True:
            try:
                jobs.get_nowait()
            except queue.Empty:
                break
        time.sleep(2)
        while True:
            try:
                results.get_nowait()
            except queue.Empty:
                break
        rows.append(summarise(a, rate, lat, len(sched), time.time() - t0))
        print(json.dumps(rows[-1]), flush=True)
    for _ in procs:
        jobs.put(None)
    for p in procs:
        p.join(timeout=30)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=["batcher", "copies"], required=True)
    p.add_argument("--rates", default="2,4,8,12,16,20", help="requests per second to try")
    p.add_argument("--seconds", type=float, default=60, help="how long requests keep arriving at each rate")
    p.add_argument("--drain-s", type=float, default=30, help="extra time allowed to finish queued work")
    p.add_argument("--budget-s", type=float, default=3.0, help="p95 latency counted as keeping up")
    p.add_argument("--max-wait-ms", type=float, default=200)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--config", default="hi_in")
    p.add_argument("--lang", default="hi")
    p.add_argument("--n", type=int, default=400, help="distinct clips to cycle through")
    p.add_argument("--max-new-tokens", type=int, default=440)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="livesim.csv")
    p.add_argument("--audio-dir")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    rates = [float(x) for x in a.rates.split(",")]
    clips, _ = bench.get_audio(a)

    if a.policy == "batcher":
        tr = load_transcriber(a)
        tr([clips[0]])
        rows = []
        for rate in rates:
            rows.append(run_batcher(a, clips, rate, tr))
            print(json.dumps(rows[-1]), flush=True)
            time.sleep(2)
    else:
        rows = run_copies(a, clips, rates)

    new = not Path(a.out).exists()
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
