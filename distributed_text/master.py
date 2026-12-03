"""
master.py  -  Jalankan di PC MASTER.

Contoh:
  python master.py --port 5000 --data-dir corpus --min-workers 3
Lalu di tiap PC worker:
  python worker.py --master <IP_PC_MASTER> --port 5000
"""
import argparse
import json
import socket
import threading
import time
from collections import Counter, deque

from common import (make_chunks, load_documents, generate_corpus,
                    process_chunk, recv_msg, send_msg, summarize)

QUIET = False


def log(*a):
    if not QUIET:
        print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class MasterState:
    def __init__(self, tasks, balancing, min_workers, max_retries, task_timeout,
                 auto_start=False, keep_alive=True, reconnect_workers=False,
                 expected_worker_keys=None):
        self.lock = threading.Lock()
        self.tasks = tasks                       # tid -> list dokumen
        self.balancing = balancing               # "dynamic" | "static"
        self.min_workers = min_workers
        self.max_retries = max_retries
        self.task_timeout = task_timeout
        self.auto_start = auto_start
        self.keep_alive = keep_alive
        self.reconnect_workers = reconnect_workers
        self.expected_worker_keys = (set(expected_worker_keys)
                                     if expected_worker_keys is not None else None)
        self.selected_workers = set()
        self.shared = deque(tasks.keys())        # antrean bersama (dynamic)
        self.queues = {}                         # antrean per worker (static)
        self.orphan = deque()                    # task yatim (static, hasil requeue)
        self.inflight = {}                       # tid -> (wid, waktu_mulai)
        self.done, self.failed = set(), set()
        self.retries = Counter()
        self.workers = {}
        self.total = Counter()
        self.total_words = 0
        self.started, self.finished = threading.Event(), threading.Event()
        self.t_start = self.t_end = None
        self._wid = 0

    # ---------- registrasi & start ----------
    def register(self, msg, addr):
        with self.lock:
            self._wid += 1
            wid = self._wid
            self.workers[wid] = {"name": msg.get("name", f"w{wid}"), "addr": addr[0],
                                 "cores": msg.get("cores", 1), "alive": True,
                                 "assigned": 0, "completed": 0, "busy": 0.0, "lost": False}
            log(f"Worker terdaftar [{wid}]: {self.workers[wid]['name']} ({addr[0]}, "
                f"{self.workers[wid]['cores']} core)")
            alive = [w for w, i in self.workers.items() if i["alive"]]
            if self.auto_start and not self.started.is_set():
                if self.expected_worker_keys is None and len(alive) >= self.min_workers:
                    self._start(alive)
                elif self.expected_worker_keys is not None:
                    matching = [
                        w for w in alive
                        if (self.workers[w]["name"], self.workers[w]["addr"])
                        in self.expected_worker_keys
                    ]
                    matching_keys = {
                        (self.workers[w]["name"], self.workers[w]["addr"])
                        for w in matching
                    }
                    if self.expected_worker_keys.issubset(matching_keys):
                        self._start(matching)
            return wid

    def start(self, wids):
        with self.lock:
            if self.started.is_set():
                return "Pemrosesan sudah dimulai."
            wids = set(wids)
            if not wids:
                return "Belum ada worker yang aktif."
            online = {wid for wid, info in self.workers.items() if info["alive"]}
            unavailable = set(wids) - online
            if unavailable:
                return "Worker tidak aktif/tidak ditemukan: " + ", ".join(
                    str(wid) for wid in sorted(unavailable))
            if len(wids) < self.min_workers:
                return f"Pilih minimal {self.min_workers} worker yang aktif."
            self._start(sorted(wids))
            return None

    def worker_status(self):
        with self.lock:
            return [
                (wid, info["name"], info["addr"], info["cores"], info["alive"])
                for wid, info in self.workers.items()
            ]

    def _start(self, wids):
        self.selected_workers = set(wids)
        if self.balancing == "static":           # bagi rata di awal, TANPA melihat kecepatan
            for w in wids:
                self.queues[w] = deque()
            for i, tid in enumerate(list(self.shared)):
                self.queues[wids[i % len(wids)]].append(tid)
            self.shared.clear()
        self.t_start = time.perf_counter()
        self.started.set()
        log(f"== {len(wids)} worker siap, pemrosesan DIMULAI "
            f"({len(self.tasks)} task, mode={self.balancing}) ==")

    # ---------- penjadwalan ----------
    def next_task(self, wid):
        with self.lock:
            if self.finished.is_set() or wid not in self.selected_workers:
                return None
            while True:
                if self.balancing == "static":
                    q = self.queues.get(wid)
                    if q:
                        tid = q.popleft()
                    elif self.orphan:
                        tid = self.orphan.popleft()
                    else:
                        return None
                else:
                    if not self.shared:
                        return None
                    tid = self.shared.popleft()
                if tid in self.done or tid in self.failed:
                    continue
                self.inflight[tid] = (wid, time.perf_counter())
                self.workers[wid]["assigned"] += 1
                return tid

    def _requeue(self, tid, reason):                      # lock sudah dipegang
        self.inflight.pop(tid, None)
        self.retries[tid] += 1
        if self.retries[tid] > self.max_retries:
            self.failed.add(tid)
            log(f"!! Task {tid} GAGAL permanen ({reason})")
            self._check_finished()
            return
        log(f"!! Task {tid} di-REQUEUE ({reason}), percobaan ke-{self.retries[tid]}")
        (self.orphan if self.balancing == "static" else self.shared).appendleft(tid)

    def complete(self, wid, tid, result, elapsed):
        with self.lock:
            if tid in self.done or tid in self.failed:
                return                                    # hasil duplikat -> abaikan
            self.inflight.pop(tid, None)
            self.done.add(tid)
            self.total.update(result["freq"])
            self.total_words += result["total_words"]
            w = self.workers[wid]
            w["completed"] += 1
            w["busy"] += elapsed
            log(f"Task {tid} selesai oleh {w['name']} ({elapsed:.2f}s) "
                f"[{len(self.done)}/{len(self.tasks)}]")
            self._check_finished()

    def _check_finished(self):
        if len(self.done) + len(self.failed) >= len(self.tasks):
            self.t_end = time.perf_counter()
            self.finished.set()

    # ---------- fault tolerance ----------
    def worker_lost(self, wid):
        with self.lock:
            info = self.workers[wid]
            if not info["alive"]:
                return
            info["alive"] = False
            mine = [t for t, (w, _) in self.inflight.items() if w == wid]
            if mine or (self.balancing == "static" and self.queues.get(wid)):
                info["lost"] = True
                log(f"!! Worker {info['name']} TERPUTUS saat masih punya pekerjaan")
            for tid in mine:
                self._requeue(tid, f"worker {info['name']} terputus")
            if self.balancing == "static" and self.queues.get(wid):
                self.orphan.extend(self.queues[wid])
                self.queues[wid].clear()

    def watchdog(self):
        while not self.finished.is_set():
            time.sleep(1.0)
            now = time.perf_counter()
            with self.lock:
                for tid, (wid, t0) in list(self.inflight.items()):
                    if now - t0 > self.task_timeout:
                        self._requeue(tid, f"timeout > {self.task_timeout}s "
                                           f"di {self.workers[wid]['name']}")


def handle_worker(conn, addr, st):
    wid = None
    try:
        msg = recv_msg(conn)
        if not msg or msg.get("type") != "register":
            return
        wid = st.register(msg, addr)
        while True:
            msg = recv_msg(conn)
            if msg is None:
                break
            if msg["type"] == "request":
                if st.finished.is_set():
                    if st.reconnect_workers:
                        send_msg(conn, {"type": "reconnect"})
                        break
                    if st.keep_alive:
                        send_msg(conn, {"type": "idle"})
                    else:
                        send_msg(conn, {"type": "done"})
                        break
                    continue
                if not st.started.is_set():
                    send_msg(conn, {"type": "wait"})
                    continue
                tid = st.next_task(wid)
                if tid is None:
                    send_msg(conn, {"type": "wait"})   # mungkin ada task yg perlu di-retry
                else:
                    send_msg(conn, {"type": "task", "task_id": tid, "docs": st.tasks[tid]})
            elif msg["type"] == "result":
                st.complete(wid, msg["task_id"], msg["result"], msg["elapsed"])
    except (ConnectionError, OSError, ValueError):
        pass
    finally:
        if wid is not None:
            st.worker_lost(wid)
        conn.close()


def show_results(st, label, sequential_elapsed=None):
    elapsed = st.t_end - st.t_start
    summ = summarize(st.total, st.total_words)
    log("=" * 60)
    log(f"HASIL {label} | mode={st.balancing}")
    log(f"Selesai dalam {elapsed:.3f} detik | {st.total_words:,} kata | "
        f"vocab {summ['vocab_size']:,} | "
        f"throughput {st.total_words / elapsed:,.0f} kata/s")
    log(f"Total retry: {sum(st.retries.values())} | "
        f"task gagal permanen: {len(st.failed)}")
    completed = sum(st.workers[wid]["completed"] for wid in st.selected_workers)
    for wid in sorted(st.selected_workers):
        worker = st.workers[wid]
        share = worker["completed"] / max(1, completed) * 100
        log(f"  {worker['name']:<20} task={worker['completed']:<4} "
            f"({share:5.1f}%) busy={worker['busy']:.2f}s "
            f"{'(TERPUTUS)' if worker['lost'] else ''}")
    log("Top 10 kata: " + ", ".join(f"{word}={count}"
                                     for word, count in summ["top_words"]))
    if sequential_elapsed is not None:
        speedup = sequential_elapsed / elapsed
        log(f"Scalability: sequential={sequential_elapsed:.3f}s | "
            f"speedup={speedup:.2f}x | "
            f"efisiensi={speedup / max(1, len(st.selected_workers)) * 100:.1f}%")
    return {"elapsed": elapsed, **summ}


def show_scalability_table(sequential_elapsed, runs):
    baseline = next(elapsed for workers, elapsed in runs if workers == 1)
    rows = [
        ["Sequential", f"{sequential_elapsed:.3f}", "-", "1.00x", "-"]
    ]
    for workers, elapsed in runs:
        speedup = sequential_elapsed / elapsed if elapsed else 0.0
        efficiency = speedup / workers * 100
        delta = baseline - elapsed
        rows.append([str(workers), f"{elapsed:.3f}", f"{delta:+.3f}",
                     f"{speedup:.2f}x", f"{efficiency:.1f}%"])

    headers = ["Worker", "Waktu (s)", "Penghematan vs 1 worker (s)",
               "Speedup vs sequential", "Efisiensi"]
    widths = [max(len(headers[i]), max(len(row[i]) for row in rows))
              for i in range(len(headers))]
    print("\nTABEL SCALABILITY", flush=True)
    print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(headers)), flush=True)
    print("-+-".join("-" * width for width in widths), flush=True)
    for row in rows:
        print(" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)), flush=True)


def main():
    global QUIET
    ap = argparse.ArgumentParser(description="Master - Distributed Text Processing")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--data-dir", default="corpus", help="folder berisi file .txt / .docx / .csv (atau satu file)")
    ap.add_argument("--csv-text-column", default=None,
                    help="nama kolom teks pada CSV; jika tidak diisi, dipilih otomatis")
    ap.add_argument("--csv-max-rows", type=int, default=100000,
                    help="maksimum baris CSV yang dibaca per file (0 = tanpa batas)")
    ap.add_argument("--generate", action="store_true",
                    help="buat korpus sintetis di --data-dir bila folder kosong/belum ada")
    ap.add_argument("--docs", type=int, default=400, help="jumlah dokumen (utk --generate)")
    ap.add_argument("--words", type=int, default=8000, help="kata per dokumen (utk --generate)")
    ap.add_argument("--chunk-size", type=int, default=5, help="jumlah dokumen per task")
    ap.add_argument("--min-workers", type=int, default=1,
                    help="jumlah minimal worker aktif yang dipilih sebelum mulai")
    ap.add_argument("--auto-start", action="store_true",
                    help="mulai otomatis setelah --min-workers worker terhubung")
    ap.add_argument("--exit-on-complete", action="store_true",
                    help="tutup master dan koneksi worker setelah semua task selesai")
    ap.add_argument("--balancing", choices=["dynamic", "static"], default="dynamic")
    ap.add_argument("--task-timeout", type=float, default=60.0)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--json-out", default=None, help="simpan ringkasan metrik ke file JSON")
    ap.add_argument("--freq-out", default=None, help="simpan frekuensi kata lengkap ke JSON")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    QUIET = args.quiet

    import os
    if args.generate and (not os.path.isdir(args.data_dir) or not any(
            f.lower().endswith((".txt", ".docx", ".csv")) for f in os.listdir(args.data_dir))):
        log(f"Membuat korpus sintetis di '{args.data_dir}' ...")
        generate_corpus(args.data_dir, args.docs, args.words)
    csv_max_rows = None if args.csv_max_rows == 0 else args.csv_max_rows
    docs = load_documents(args.data_dir, args.csv_text_column, csv_max_rows)
    if not docs:
        raise SystemExit(f"Tidak ada file .txt/.docx/.csv di '{args.data_dir}'. Gunakan --generate.")
    chunks = make_chunks(docs, args.chunk_size)
    tasks = {i: c for i, c in enumerate(chunks)}
    log(f"{len(docs)} dokumen -> {len(tasks)} task (chunk={args.chunk_size})")

    if args.min_workers < 1:
        raise SystemExit("--min-workers harus minimal 1.")
    st = MasterState(tasks, args.balancing, args.min_workers, args.max_retries,
                     args.task_timeout, auto_start=args.auto_start,
                     keep_alive=not args.exit_on_complete)
    state_ref = [st]
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(64)
    srv.settimeout(0.5)
    log(f"Master mendengarkan di {args.host}:{args.port}.")
    threading.Thread(target=st.watchdog, daemon=True).start()

    stop_accepting = threading.Event()

    def accept_workers():
        while not stop_accepting.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=handle_worker, args=(conn, addr, state_ref[0]),
                             daemon=True).start()

    threading.Thread(target=accept_workers, daemon=True).start()

    try:
        test_mode = "distributed"
        selected_keys = []
        sequential_elapsed = None
        scalability_runs = []
        if args.auto_start:
            st.finished.wait()
        else:
            while not st.started.is_set():
                log("Menu pengujian:")
                log("  1. Distributed Processing")
                log("  2. Scalability (1, 2, 4, 6, dan 9 worker)")
                log("  3. Bandingkan load balancing (static vs dynamic)")
                command = input("Pilih 1-3, atau 'status' untuk daftar worker: ").strip().lower()
                if command == "status":
                    status = st.worker_status()
                    if not status:
                        log("Belum ada worker yang terhubung.")
                    for wid, name, addr, cores, alive in status:
                        log(f"  [{wid}] {name} - {addr}, {cores} core, "
                            f"{'aktif' if alive else 'terputus'}")
                    continue
                if command not in ("1", "2", "3"):
                    log("Pilihan tidak valid.")
                    continue

                status = st.worker_status()
                active = [item for item in status if item[4]]
                if not active:
                    log("Belum ada worker yang aktif.")
                    continue

                if command == "2":
                    if len(active) < 9:
                        log(f"Scalability memerlukan 9 worker aktif; saat ini {len(active)}.")
                        continue
                    selection = input(
                        "Pilih tepat 9 ID worker; Enter = gunakan 9 worker aktif pertama: "
                    ).strip()
                    if selection:
                        try:
                            selected = [int(value.strip()) for value in selection.split(",")]
                        except ValueError:
                            log("ID worker harus berupa angka dipisahkan koma.")
                            continue
                        if len(selected) != 9 or len(set(selected)) != 9:
                            log("Scalability memerlukan tepat 9 ID worker yang berbeda.")
                            continue
                        active_ids = {item[0] for item in active}
                        if not set(selected).issubset(active_ids):
                            log("Semua ID yang dipilih harus merupakan worker aktif.")
                            continue
                    else:
                        selected = [item[0] for item in active[:9]]
                else:
                    selection = input(
                        "Masukkan ID worker dipisahkan koma; Enter = semua worker aktif: "
                    ).strip()
                    if selection:
                        try:
                            selected = [int(value.strip()) for value in selection.split(",")]
                        except ValueError:
                            log("ID worker harus berupa angka dipisahkan koma.")
                            continue
                    else:
                        selected = [item[0] for item in active]

                worker_by_id = {item[0]: item for item in status}
                selected_keys = [
                    (worker_by_id[wid][1], worker_by_id[wid][2])
                    for wid in selected if wid in worker_by_id and worker_by_id[wid][4]
                ]

                if command == "3":
                    st.balancing = "static"
                    st.reconnect_workers = True
                    test_mode = "load_balance_compare"
                elif command == "2":
                    st.balancing = "dynamic"
                    st.reconnect_workers = True
                    st.min_workers = 1
                    test_mode = "scalability"
                    start = time.perf_counter()
                    process_chunk(docs)
                    sequential_elapsed = time.perf_counter() - start
                else:
                    st.balancing = args.balancing
                    test_mode = "distributed"

                workers_for_first_run = selected[:1] if command == "2" else selected
                error = st.start(workers_for_first_run)
                if error:
                    log(error)
                    continue

            st.finished.wait()

        if not st.finished.is_set():
            return

        def run_next_round(worker_keys, reconnect_workers=False):
            expected_keys = set(worker_keys)
            next_state = MasterState(
                tasks, "dynamic", len(expected_keys), args.max_retries,
                args.task_timeout, auto_start=True,
                keep_alive=not args.exit_on_complete,
                reconnect_workers=reconnect_workers,
                expected_worker_keys=expected_keys
            )
            state_ref[0] = next_state
            threading.Thread(target=next_state.watchdog, daemon=True).start()

            deadline = time.monotonic() + max(30.0, args.task_timeout * 2)
            while not next_state.started.wait(0.2):
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Worker pilihan tidak semuanya tersambung kembali untuk putaran berikutnya."
                    )
            next_state.finished.wait()
            return next_state

        if test_mode == "load_balance_compare":
            static_state = st
            show_results(static_state, "PUTARAN STATIC")
            st = run_next_round(selected_keys)
            dynamic_result = show_results(st, "PUTARAN DYNAMIC")
            static_elapsed = static_state.t_end - static_state.t_start
            improvement = ((static_elapsed - dynamic_result["elapsed"]) /
                           static_elapsed * 100) if static_elapsed else 0.0
            ratio = (static_elapsed / dynamic_result["elapsed"]
                     if dynamic_result["elapsed"] else 0.0)
            log(f"Perbandingan: static={static_elapsed:.3f}s, "
                f"dynamic={dynamic_result['elapsed']:.3f}s, "
                f"speedup={ratio:.2f}x, pengurangan waktu={improvement:+.1f}%")
        elif test_mode == "scalability":
            scalability_runs = []
            result = show_results(st, "SCALABILITY 1 WORKER", sequential_elapsed)
            scalability_runs.append({"workers": 1, "elapsed": result["elapsed"]})
            for worker_count in (2, 4, 6, 9):
                st = run_next_round(
                    selected_keys[:worker_count], reconnect_workers=worker_count < 9
                )
                result = show_results(
                    st, f"SCALABILITY {worker_count} WORKER", sequential_elapsed
                )
                scalability_runs.append(
                    {"workers": worker_count, "elapsed": result["elapsed"]}
                )
            show_scalability_table(sequential_elapsed, [
                (run["workers"], run["elapsed"]) for run in scalability_runs
            ])
        else:
            show_results(st, test_mode.upper(), sequential_elapsed)

        time.sleep(0.5)
        summ = summarize(st.total, st.total_words)
        elapsed = st.t_end - st.t_start
        if args.json_out:
            out = {"elapsed": elapsed, "balancing": st.balancing, "n_tasks": len(tasks),
                   "n_docs": len(docs), "retries": sum(st.retries.values()),
                   "failed_tasks": len(st.failed), **summ,
                   "workers": {st.workers[wid]["name"]: {
                       "completed": st.workers[wid]["completed"],
                       "busy": st.workers[wid]["busy"],
                       "lost": st.workers[wid]["lost"]
                   } for wid in st.selected_workers}}
            if test_mode == "scalability":
                out["sequential_elapsed"] = sequential_elapsed
                out["scalability_runs"] = scalability_runs
            with open(args.json_out, "w") as f:
                json.dump(out, f, indent=2)
        if args.freq_out:
            with open(args.freq_out, "w", encoding="utf-8") as f:
                json.dump(dict(st.total.most_common()), f, ensure_ascii=False)

        if not args.exit_on_complete:
            log("Worker tetap terhubung dalam keadaan idle. Tekan Ctrl+C untuk menutup master.")
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        log("Dihentikan pengguna.")
    finally:
        stop_accepting.set()
        srv.close()


if __name__ == "__main__":
    main()
