# Distributed Text Processing (Master-Worker) - Python

Hanya memakai library standar Python 3.8+ (matplotlib opsional untuk grafik).

## File
| File | Fungsi |
|---|---|
| `master.py` | Dijalankan di PC master: memecah task, membagi ke worker, menggabungkan hasil |
| `worker.py` | Dijalankan di PC worker: menerima task, memproses paralel di semua core |
| `common.py` | Protokol jaringan, tokenisasi/frekuensi kata, loader `.txt`, `.docx`, dan `.csv`, generator korpus |
| `benchmark.py` | Pengujian otomatis (sequential, local parallel, distributed, load balancing, fault tolerance, scalability) |
| `uji_evaluasi.py` | Runner evaluasi otomatis; worker distributed berjalan lokal melalui `localhost` |

## Menjalankan di banyak PC
1. Salin folder ini ke semua PC (satu jaringan/WiFi/LAN yang sama). Buka port 5000 di firewall PC master.
2. **PC master** (cek IP dengan `ipconfig` / `ip a`):
   ```
   python master.py --port 5000 --generate --docs 400 --words 8000
   ```
   (`--generate` membuat korpus sintetis di folder `corpus`. Untuk dokumen asli `.txt`, `.docx`, atau `.csv`—termasuk subfolder—taruh file di folder `corpus` tanpa `--generate`.)
3. **Tiap PC worker** jalankan:
   ```
   python worker.py --master 192.168.1.10 --port 5000
   ```
   Ganti alamat IP dengan IP PC master. Di menu master, pilih **1** untuk Distributed Processing, **2** untuk Scalability dengan 1, 2, 4, 6, dan 9 worker, atau **3** untuk membandingkan load balancing static dan dynamic.

Opsi Scalability memerlukan 9 worker aktif. Masukkan 9 ID worker atau tekan Enter untuk memakai 9 worker aktif pertama. Master menjalankan ulang dataset yang sama untuk tiap jumlah worker dan menampilkan tabel waktu, penghematan waktu terhadap 1 worker, speedup, serta efisiensi. Opsi 3 menjalankan dua putaran dengan worker yang sama. Pada kedua opsi, worker menyambung kembali otomatis di antara putaran, jadi salin versi terbaru `worker.py` ke semua PC worker. Ketik `status` untuk melihat worker yang terhubung. Setelah task selesai, master dan worker tetap idle; tekan Ctrl+C di master untuk menutup sesi. Gunakan `--exit-on-complete` agar master dan worker mengakhiri sesi setelah selesai.

## Membaca data CSV
Taruh file `.csv` di folder `corpus` atau berikan `--data-dir data.csv`.
Setiap baris CSV diperlakukan sebagai satu dokumen. Project mencoba memilih
kolom teks secara otomatis (misalnya `text`, `content`, `isi`, `review`, atau
`description`). Untuk memilih kolom secara eksplisit:
```
python master.py --data-dir data.csv --csv-text-column pesan
python benchmark.py --data-dir data.csv --csv-text-column pesan
python uji_evaluasi.py --data-dir data.csv --csv-text-column pesan
```

## Opsi penting
- Master: `--min-workers N` (minimal worker yang dipilih), `--auto-start` (mulai otomatis setelah jumlah minimal worker terhubung), `--exit-on-complete` (tutup setelah task selesai), `--balancing dynamic|static`, `--chunk-size`, `--task-timeout`, `--max-retries`, `--json-out hasil.json`, `--freq-out freq.json`
- Worker: `--cores N`, `--slowdown 3` (simulasi worker lambat), `--fail-after 4` (simulasi crash)

## Pengujian otomatis (satu komputer)
```
python benchmark.py
python benchmark.py --docs 200 --words 5000     # lebih cepat
```
Hasil: tabel di terminal, `results/benchmark_results.csv`, `results/scalability.png`.
