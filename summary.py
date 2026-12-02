import csv, sys
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results.csv")))
print("| Lang | Model | Setup | Audio-h per GPU-h | p50 (s) | p95 (s) | GPU util | Peak MiB | WER % | Tokens per audio-s | Hit cap % |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    setup = f"{r['workers']} copies" if r["workers"] != "1" else (f"batch {r['batch']}" if r["batch"] != "1" else "1 copy")
    if r.get("label"):
        setup += f" ({r['label']})"
    m = r["model"].split("/")[-1]
    if r["status"] != "ok":
        print(f"| {r.get('lang','')} | {m} | {setup} | failed: {r.get('error','')[:50]} | | | | | | | | |")
        continue
    print(f"| {r.get('lang','')} | {m} | {setup} | {r['audio_hours_per_gpu_hour']} | {r['p50_latency_s']} | {r['p95_latency_s']} | "
          f"{r['avg_gpu_util_pct']}% | {r['peak_gpu_mem_mib']} | {r.get('wer_pct','')} | {r.get('text_tokens_per_audio_s','')} | {r.get('hit_token_limit_pct','')} |")
