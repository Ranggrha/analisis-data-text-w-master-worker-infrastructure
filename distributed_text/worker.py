"""
worker.py  -  Jalankan di PC WORKER (boleh banyak PC / banyak proses).

Contoh:
  python worker.py --master 192.168.1.10 --port 5000
Opsi simulasi untuk pengujian:
  --slowdown 3      worker dibuat 3x lebih lambat (uji load balancing)
  --fail-after 4    worker crash setelah 4 task (uji fault tolerance)
"""
import argparse
import multiprocessing as mp
import os
import socket
import time

from common import merge_results, process_chunk, recv_msg, send_msg


def connect(host, port, timeout=None):
    t0 = time.time()
    while True:
        try:
            return socket.create_connection((host, port), timeout=10)
        except OSError:
            if timeout is not None and time.time() - t0 > timeout:
                raise SystemExit(f"Tidak bisa terhubung ke master {host}:{port}")
            time.sleep(2)


def run_task(docs, pool, cores):
    """PARALLEL PROCESSING: bagi dokumen ke seluruh core CPU di worker ini."""
    if pool is None or len(docs) < 2:
        return process_chunk(docs)
    parts = [docs[i::cores] for i in range(cores) if docs[i::cores]]
    return merge_results(pool.map(process_chunk, parts))


def main():
    ap = argparse.ArgumentParser(description="Worker - Distributed Text Processing")
    ap.add_argument("--master", default="127.0.0.1", help="IP/hostname PC master")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--name", default=socket.gethostname() + f"-{os.getpid()}")
    ap.add_argument("--cores", type=int, default=mp.cpu_count(), help="jumlah proses paralel")
    ap.add_argument("--slowdown", type=float, default=1.0, help="simulasi worker lambat")
    ap.add_argument("--fail-after", type=int, default=None, help="simulasi crash")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    say = (lambda *a: None) if args.quiet else (lambda *a: print(
        time.strftime("[%H:%M:%S]"), f"[{args.name}]", *a, flush=True))

    pool = None
    sock = None
    done = 0
    try:
        while True:
            sock = None
            try:
                say(f"Menunggu koneksi ke master {args.master}:{args.port} ...")
                sock = connect(args.master, args.port)
                send_msg(sock, {"type": "register", "name": args.name, "cores": args.cores})
                if pool is None and args.cores > 1:
                    pool = mp.Pool(args.cores)
                say(f"Terhubung ke {args.master}:{args.port} dengan {args.cores} core")
                idle_logged = False
                while True:
                    send_msg(sock, {"type": "request"})
                    msg = recv_msg(sock)
                    if msg is None:
                        raise ConnectionError("Koneksi master ditutup")
                    if msg["type"] == "done":
                        say("Master mengakhiri sesi.")
                        return
                    if msg["type"] == "reconnect":
                        say("Putaran selesai; menyambung kembali untuk putaran berikutnya.")
                        break
                    if msg["type"] == "idle":
                        if not idle_logged:
                            say("Task master selesai; tetap terhubung menunggu task berikutnya.")
                            idle_logged = True
                        time.sleep(1.0)
                        continue
                    if msg["type"] == "wait":
                        time.sleep(0.2)
                        continue
                    idle_logged = False
                    if args.fail_after is not None and done >= args.fail_after:
                        say(f"*** SIMULASI CRASH setelah {done} task (task {msg['task_id']} hilang) ***")
                        if pool:
                            pool.terminate()
                        os._exit(1)
                    t0 = time.perf_counter()
                    result = run_task(msg["docs"], pool, args.cores)
                    if args.slowdown > 1:
                        time.sleep((time.perf_counter() - t0) * (args.slowdown - 1))
                    elapsed = time.perf_counter() - t0
                    send_msg(sock, {"type": "result", "task_id": msg["task_id"],
                                    "result": result, "elapsed": elapsed})
                    done += 1
                    say(f"Task {msg['task_id']} selesai ({elapsed:.2f}s)")
            except (ConnectionError, OSError):
                say("Koneksi ke master terputus; worker tetap berjalan dan akan mencoba kembali.")
            finally:
                if sock:
                    sock.close()
                sock = None
    finally:
        if pool:
            pool.terminate()
        if sock:
            sock.close()
    say(f"Selesai. Total task diproses: {done}")


if __name__ == "__main__":
    main()
