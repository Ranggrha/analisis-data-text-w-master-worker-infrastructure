"""Menjalankan evaluasi sequential, local parallel, dan master-worker.

Contoh:
  python uji_evaluasi.py
  python uji_evaluasi.py --docs 200 --words 5000 --workers 1 2 4 6 9

Worker untuk skenario distributed dijalankan sebagai proses lokal melalui
localhost, dengan mekanisme yang sama seperti benchmark.py.
"""
import argparse
import csv
import multiprocessing as mp
import os
import tempfile
import time

from benchmark import run_distributed
from common import (generate_corpus, load_documents, make_chunks, merge_results,
                    process_chunk, summarize)


def main():
    parser = argparse.ArgumentParser(description="Pengujian evaluasi master-worker")
    parser.add_argument("--data-dir", default=None,
                        help="folder dokumen .txt/.docx/.csv; default membuat korpus sementara")
    parser.add_argument("--csv-text-column", default=None,
                        help="nama kolom teks pada CSV")
    parser.add_argument("--csv-max-rows", type=int, default=100000,
                        help="maksimum baris CSV yang dibaca per file (0 = tanpa batas)")
    parser.add_argument("--docs", type=int, default=100, help="jumlah dokumen korpus sementara")
    parser.add_argument("--words", type=int, default=2000,
                        help="jumlah kata per dokumen korpus sementara")
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 6, 9],
                        help="jumlah worker untuk uji distributed dan scalability")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    if not args.workers or any(n < 1 for n in args.workers):
        parser.error("--workers harus berisi angka minimal 1")
    if args.chunk_size < 1 or args.docs < 1 or args.words < 1:
        parser.error("--chunk-size, --docs, dan --words harus minimal 1")

    temp_dir = None
    data_dir = args.data_dir
    if data_dir is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="uji_evaluasi_")
        data_dir = temp_dir.name
        generate_corpus(data_dir, args.docs, args.words)

    try:
        csv_max_rows = None if args.csv_max_rows == 0 else args.csv_max_rows
        docs = load_documents(data_dir, args.csv_text_column, csv_max_rows)
        if not docs:
            parser.error(f"Tidak ada dokumen .txt/.docx/.csv yang dapat dibaca di '{data_dir}'")
        chunks = make_chunks(docs, args.chunk_size)

        def result_is_correct(result):
            return (result["total_words"] == reference_summary["total_words"] and
                    result["vocab_size"] == reference_summary["vocab_size"] and
                    result["top_words"] == reference_summary["top_words"])

        rows = []

        def add_row(test, workers, elapsed, retries=0, failed=0, correct=True):
            speedup = sequential_time / elapsed if elapsed else 0.0
            rows.append([test, workers, f"{elapsed:.3f}", f"{speedup:.2f}",
                         f"{speedup / workers:.2f}", correct, retries, failed])

        print(f"Dataset: {len(docs)} dokumen, {len(chunks)} task")

        start = time.perf_counter()
        reference = process_chunk(docs)
        sequential_time = time.perf_counter() - start
        reference_summary = summarize(reference["freq"], reference["total_words"])
        add_row("sequential", 1, sequential_time)
        print(f"[a] Sequential: {sequential_time:.3f} s")

        cpu_count = mp.cpu_count()
        local_processes = sorted({1, min(2, cpu_count), min(4, cpu_count)})
        for count in local_processes:
            start = time.perf_counter()
            with mp.Pool(count) as pool:
                merged = merge_results(pool.map(process_chunk, chunks))
            elapsed = time.perf_counter() - start
            summary = summarize(merged["freq"], merged["total_words"])
            add_row("local_parallel", count, elapsed,
                    correct=result_is_correct(summary))
            print(f"[b] Local parallel ({count} proses): {elapsed:.3f} s")

        for count in args.workers:
            result = run_distributed(count, data_dir, args.chunk_size,
                                     csv_text_column=args.csv_text_column)
            add_row("distributed_scalability", count, result["elapsed"],
                    result["retries"], result["failed_tasks"], result_is_correct(result))
            print(f"[c/f] Distributed ({count} worker): {result['elapsed']:.3f} s, "
                  f"hasil benar={result_is_correct(result)}")

        slowdowns = [1, 1, 2, 4]
        for mode in ("static", "dynamic"):
            result = run_distributed(4, data_dir, args.chunk_size,
                                     balancing=mode, slowdowns=slowdowns,
                                     csv_text_column=args.csv_text_column)
            distribution = ", ".join(
                f"{name}:{info['completed']}"
                for name, info in sorted(result["workers"].items()))
            add_row(f"load_balance_{mode}", 4, result["elapsed"],
                    result["retries"], result["failed_tasks"], result_is_correct(result))
            print(f"[d] Load balancing {mode}: {result['elapsed']:.3f} s; "
                  f"task per worker: {distribution}")

        baseline = run_distributed(4, data_dir, args.chunk_size,
                                   csv_text_column=args.csv_text_column)
        fault = run_distributed(4, data_dir, args.chunk_size,
                                slowdowns=[4, 1, 4, 4], fail_after={1: 3},
                                csv_text_column=args.csv_text_column)
        add_row("fault_tolerance_normal", 4, baseline["elapsed"],
                baseline["retries"], baseline["failed_tasks"], result_is_correct(baseline))
        add_row("fault_tolerance_worker_crash", 4, fault["elapsed"],
                fault["retries"], fault["failed_tasks"], result_is_correct(fault))
        print(f"[e] Fault tolerance: retry={fault['retries']}, "
              f"task gagal={fault['failed_tasks']}, "
              f"hasil benar={result_is_correct(fault)}")

        os.makedirs(args.out_dir, exist_ok=True)
        output_path = os.path.join(args.out_dir, "uji_evaluasi_results.csv")
        with open(output_path, "w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["test", "workers_or_processes", "elapsed_s", "speedup",
                             "efficiency", "result_correct", "retries", "failed_tasks"])
            writer.writerows(rows)
        print(f"Hasil tersimpan di: {output_path}")
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
