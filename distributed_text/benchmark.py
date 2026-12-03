"""
benchmark.py - Pengujian & evaluasi performa (otomatis, di SATU komputer).

Menjalankan: Sequential, Local Parallel, Distributed (1,2,4,6,9 worker),
Dynamic vs Static Load Balancing, dan Fault Tolerance.
Master & worker dijalankan sebagai proses terpisah lewat socket localhost,
jadi alur jaringannya sama persis dengan penggunaan di banyak PC.

  python benchmark.py                       # default
  python benchmark.py --docs 200 --words 5000   # dataset lebih kecil (cepat)
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time

from common import (generate_corpus, load_documents, make_chunks, merge_results,
                    process_chunk, summarize)

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
_port = [6100]


def next_port():
    _port[0] += 1
    return _port[0]


def run_distributed(n_workers, data_dir, chunk, balancing="dynamic", cores=1,
                    slowdowns=None, fail_after=None, task_timeout=60,
                    csv_text_column=None):
    port = next_port()
    out = tempfile.mktemp(suffix=".json")
    master_cmd = [
        PY, os.path.join(HERE, "master.py"), "--port", str(port), "--data-dir", data_dir,
        "--chunk-size", str(chunk), "--min-workers", str(n_workers),
        "--auto-start", "--exit-on-complete", "--balancing", balancing, "--json-out", out,
        "--task-timeout", str(task_timeout),
        "--quiet",
    ]
    if csv_text_column:
        master_cmd.extend(["--csv-text-column", csv_text_column])
    master = subprocess.Popen(master_cmd)
    time.sleep(0.7)
    workers = []
    for i in range(n_workers):
        cmd = [PY, os.path.join(HERE, "worker.py"), "--master", "127.0.0.1",
               "--port", str(port), "--name", f"w{i + 1}", "--cores", str(cores), "--quiet"]
        if slowdowns and slowdowns[i] != 1:
            cmd += ["--slowdown", str(slowdowns[i])]
        if fail_after and i in fail_after:
            cmd += ["--fail-after", str(fail_after[i])]
        workers.append(subprocess.Popen(cmd))
    master.wait(timeout=1800)
    for w in workers:
        try:
            w.wait(timeout=10)
        except subprocess.TimeoutExpired:
            w.kill()
    with open(out) as f:
        res = json.load(f)
    os.remove(out)
    return res


def table(title, header, rows):
    print(f"\n{title}")
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = " | ".join(h.ljust(w) for h, w in zip(header, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print(" | ".join(str(x).ljust(w) for x, w in zip(r, widths)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="corpus")
    ap.add_argument("--docs", type=int, default=400)
    ap.add_argument("--words", type=int, default=8000)
    ap.add_argument("--csv-text-column", default=None,
                    help="nama kolom teks pada CSV")
    ap.add_argument("--csv-max-rows", type=int, default=100000,
                    help="maksimum baris CSV yang dibaca per file (0 = tanpa batas)")
    ap.add_argument("--chunk-size", type=int, default=5)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 6, 9])
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if not os.path.isdir(args.data_dir) or not any(
            f.lower().endswith((".txt", ".docx", ".csv")) for f in os.listdir(args.data_dir)):
        print(f"Membuat korpus: {args.docs} dokumen x {args.words} kata ...")
        generate_corpus(args.data_dir, args.docs, args.words)
    csv_max_rows = None if args.csv_max_rows == 0 else args.csv_max_rows
    docs = load_documents(args.data_dir, args.csv_text_column, csv_max_rows)
    chunks = make_chunks(docs, args.chunk_size)
    mb = sum(len(d[1]) for d in docs) / 1e6
    print(f"Dataset: {len(docs)} dokumen ({mb:.1f} MB), {len(chunks)} task, CPU lokal: {mp.cpu_count()} core")
    rows_csv = []

    # ---- (a) Sequential baseline ------------------------------------------------
    t0 = time.perf_counter()
    ref = process_chunk(docs)
    t_seq = time.perf_counter() - t0
    ref_sum = summarize(ref["freq"], ref["total_words"])
    table("(a) SEQUENTIAL (baseline)", ["metode", "waktu (s)", "kata", "vocab"],
          [["sequential", f"{t_seq:.3f}", f"{ref['total_words']:,}", f"{ref_sum['vocab_size']:,}"]])
    rows_csv.append(["sequential", 1, t_seq, 1.0, 1.0, True])

    def ok(res):
        return (res["total_words"] == ref_sum["total_words"] and
                res["vocab_size"] == ref_sum["vocab_size"] and
                res["top_words"] == ref_sum["top_words"])

    # ---- (b) Local parallel -----------------------------------------------------
    rows = []
    local_ns = sorted({n for n in [1, 2, 4, mp.cpu_count()] if n <= mp.cpu_count()})
    for n in local_ns:
        with mp.Pool(n) as pool:
            t0 = time.perf_counter()
            merged = merge_results(pool.map(process_chunk, chunks))
            t = time.perf_counter() - t0
        s = summarize(merged["freq"], merged["total_words"])
        rows.append([n, f"{t:.3f}", f"{t_seq / t:.2f}x", f"{t_seq / t / n * 100:.0f}%", ok(s)])
        rows_csv.append(["local_parallel", n, t, t_seq / t, t_seq / t / n, ok(s)])
    table("(b) LOCAL PARALLEL (multiprocessing, 1 PC)",
          ["proses", "waktu (s)", "speedup", "efisiensi", "hasil benar"], rows)

    # ---- (c)+(f) Distributed & scalability --------------------------------------
    rows, scal = [], []
    for n in args.workers:
        print(f"  ... distributed dengan {n} worker", flush=True)
        r = run_distributed(n, args.data_dir, args.chunk_size,
                            csv_text_column=args.csv_text_column)
        sp = t_seq / r["elapsed"]
        rows.append([n, f"{r['elapsed']:.3f}", f"{sp:.2f}x", f"{sp / n * 100:.0f}%", ok(r)])
        rows_csv.append(["distributed", n, r["elapsed"], sp, sp / n, ok(r)])
        scal.append((n, r["elapsed"], sp, sp / n))
    table("(c/f) DISTRIBUTED & SCALABILITY (1 core per worker, dynamic balancing)",
          ["worker", "waktu (s)", "speedup", "efisiensi", "hasil benar"], rows)

    # ---- (d) Load balancing -----------------------------------------------------
    slow = [1, 1, 2, 4]
    rows = []
    for mode in ["static", "dynamic"]:
        print(f"  ... load balancing: {mode}", flush=True)
        r = run_distributed(4, args.data_dir, args.chunk_size, balancing=mode, slowdowns=slow,
                            csv_text_column=args.csv_text_column)
        dist = ", ".join(f"{k}:{v['completed']}" for k, v in sorted(r["workers"].items()))
        rows.append([mode, f"{r['elapsed']:.3f}", dist, ok(r)])
        rows_csv.append([f"loadbalance_{mode}", 4, r["elapsed"], t_seq / r["elapsed"], "", ok(r)])
    table("(d) DYNAMIC LOAD BALANCING (4 worker heterogen: kecepatan 1x,1x,1/2x,1/4x)",
          ["mode", "waktu (s)", "task per worker", "hasil benar"], rows)

    # ---- (e) Fault tolerance ----------------------------------------------------
    print("  ... fault tolerance", flush=True)
    base = run_distributed(4, args.data_dir, args.chunk_size,
                           csv_text_column=args.csv_text_column)
    ft = run_distributed(4, args.data_dir, args.chunk_size, fail_after={1: 3},
                         csv_text_column=args.csv_text_column)
    rows = [["tanpa kegagalan", f"{base['elapsed']:.3f}", base["retries"], base["failed_tasks"], ok(base)],
            ["w2 crash setelah 3 task", f"{ft['elapsed']:.3f}", ft["retries"], ft["failed_tasks"], ok(ft)]]
    table("(e) FAULT TOLERANCE (4 worker, 1 worker di-crash-kan)",
          ["skenario", "waktu (s)", "task di-retry", "task gagal", "hasil benar"], rows)
    rows_csv.append(["fault_tolerance", 4, ft["elapsed"], t_seq / ft["elapsed"], "", ok(ft)])

    # ---- simpan -----------------------------------------------------------------
    csv_path = os.path.join(args.out_dir, "benchmark_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["skenario", "jumlah_proses_worker", "waktu_s", "speedup", "efisiensi", "hasil_benar"])
        w.writerows(rows_csv)
    print(f"\nHasil disimpan: {csv_path}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ns = [s[0] for s in scal]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        ax[0].plot(ns, [s[1] for s in scal], "o-"); ax[0].axhline(t_seq, ls="--", c="gray", label="sequential")
        ax[0].set(title="Waktu eksekusi", xlabel="jumlah worker", ylabel="detik"); ax[0].legend()
        ax[1].plot(ns, [s[2] for s in scal], "o-", label="aktual"); ax[1].plot(ns, ns, "--", c="gray", label="ideal")
        ax[1].set(title="Speedup", xlabel="jumlah worker"); ax[1].legend()
        ax[2].plot(ns, [s[3] * 100 for s in scal], "o-")
        ax[2].set(title="Efisiensi (%)", xlabel="jumlah worker")
        plt.tight_layout()
        p = os.path.join(args.out_dir, "scalability.png")
        plt.savefig(p, dpi=120)
        print(f"Grafik disimpan: {p}")
    except ImportError:
        print("(matplotlib tidak terpasang -> grafik dilewati; pip install matplotlib)")


if __name__ == "__main__":
    main()
