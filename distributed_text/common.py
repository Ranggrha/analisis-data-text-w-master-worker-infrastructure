"""
common.py
Modul bersama untuk Master, Worker, dan Benchmark.
Berisi: protokol jaringan, fungsi pemrosesan teks, dan generator korpus.
"""
import json
import os
import random
import re
import socket
import struct
import csv
from collections import Counter

# ----------------------------------------------------------------------------
# 1. PROTOKOL JARINGAN (pesan JSON dengan prefix panjang 4 byte)
# ----------------------------------------------------------------------------
def send_msg(sock: socket.socket, obj: dict) -> None:
    data = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)) + data)


def _recv_exact(sock: socket.socket, n: int):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock: socket.socket):
    """Mengembalikan dict, atau None jika koneksi ditutup."""
    header = _recv_exact(sock, 4)
    if header is None:
        return None
    (length,) = struct.unpack(">I", header)
    body = _recv_exact(sock, length)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))


# ----------------------------------------------------------------------------
# 2. PEMROSESAN TEKS (tokenisasi, frekuensi kata, analisis dokumen)
# ----------------------------------------------------------------------------
STOPWORDS_ID = ["yang", "dan", "di", "ke", "dari", "dalam", "untuk", "pada",
                "dengan", "adalah", "ini", "itu", "atau", "juga", "akan",
                "oleh", "sebagai", "tidak", "ada", "dapat", "telah", "karena"]
STOPWORDS = set(STOPWORDS_ID) | {"the", "of", "and", "to", "in", "is", "a", "for"}
TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def process_document(doc_id, text):
    """Tokenisasi + frekuensi kata + statistik dokumen untuk SATU dokumen."""
    tokens = TOKEN_RE.findall(text.lower())
    words = [w for w in tokens if len(w) > 1 and w not in STOPWORDS]
    freq = Counter(words)
    n_sent = max(1, text.count(".") + text.count("!") + text.count("?"))
    n_words = len(words)
    stats = {
        "doc_id": doc_id,
        "n_tokens": len(tokens),
        "n_words": n_words,
        "n_unique": len(freq),
        "n_unique_bigrams": len(set(zip(words, words[1:]))),
        "avg_word_len": round(sum(map(len, words)) / max(1, n_words), 2),
        "avg_sentence_len": round(len(tokens) / n_sent, 2),
        "top_words": freq.most_common(5),
    }
    return freq, stats


def process_chunk(docs):
    """
    Memproses satu kumpulan dokumen: docs = [[doc_id, text], ...]
    Dipakai oleh: baseline sequential, local parallel, dan worker.
    """
    total = Counter()
    stats = []
    for doc_id, text in docs:
        freq, st = process_document(doc_id, text)
        total.update(freq)
        stats.append(st)
    return {"freq": dict(total),
            "total_words": sum(s["n_words"] for s in stats),
            "docs": stats}


def merge_results(results):
    """Menggabungkan beberapa hasil process_chunk menjadi satu."""
    total = Counter()
    stats = []
    total_words = 0
    for r in results:
        total.update(r["freq"])
        stats.extend(r["docs"])
        total_words += r["total_words"]
    return {"freq": dict(total), "total_words": total_words, "docs": stats}


def make_chunks(docs, chunk_size):
    """TASK DECOMPOSITION: pecah daftar dokumen menjadi task-task kecil."""
    return [docs[i:i + chunk_size] for i in range(0, len(docs), chunk_size)]


def summarize(freq: dict, total_words: int, top_n: int = 10) -> dict:
    """Ringkasan hasil (dipakai juga untuk verifikasi kebenaran)."""
    top = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
    return {"total_words": total_words, "vocab_size": len(freq),
            "top_words": [[w, c] for w, c in top]}


# ----------------------------------------------------------------------------
# 3. DATASET: generator korpus sintetis & loader folder .txt
# ----------------------------------------------------------------------------
_BASE_WORDS = ("teknologi komputer data sistem jaringan proses paralel terdistribusi "
               "algoritma analisis teks dokumen kata frekuensi master worker tugas "
               "kinerja memori prosesor server klien pesan hasil waktu kecepatan "
               "efisiensi pembagian beban dinamis kegagalan pemulihan pengujian "
               "informasi bahasa indonesia penelitian mahasiswa universitas ilmu "
               "pengetahuan program aplikasi perangkat lunak keras basis pengguna").split()
_SYL = ["ba", "ka", "la", "ma", "na", "ta", "sa", "ra", "da", "pa", "ri", "ni",
        "mi", "si", "ti", "ku", "lu", "mu", "su", "tu", "be", "ke", "me", "ne", "se", "te"]


def generate_corpus(out_dir, n_docs=400, words_per_doc=8000, seed=42, vocab_size=4000):
    """Membuat n_docs file .txt dengan distribusi kata ala Zipf."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    vocab = list(STOPWORDS_ID) + _BASE_WORDS
    seen = set(vocab)
    while len(vocab) < vocab_size:
        w = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 4)))
        if w not in seen:
            seen.add(w)
            vocab.append(w)
    cum, s = [], 0.0
    for rank in range(len(vocab)):
        s += 1.0 / (rank + 3)
        cum.append(s)
    for i in range(n_docs):
        words = rng.choices(vocab, cum_weights=cum, k=words_per_doc)
        sents, j = [], 0
        while j < len(words):
            L = rng.randint(8, 18)
            sents.append(" ".join(words[j:j + L]).capitalize() + ".")
            j += L
        with open(os.path.join(out_dir, f"doc_{i:04d}.txt"), "w", encoding="utf-8") as f:
            f.write(" ".join(sents))


def read_docx(path):
    """Membaca teks dari .docx (tanpa library tambahan: .docx = ZIP berisi XML)."""
    import zipfile
    import xml.etree.ElementTree as ET
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paragraphs = []
    for p in root.iter(ns + "p"):
        parts = []
        for node in p.iter():
            if node.tag == ns + "t" and node.text:
                parts.append(node.text)
            elif node.tag in (ns + "tab", ns + "br"):
                parts.append(" ")
        line = "".join(parts).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def read_csv(path, text_column=None, max_rows=None):
    """
    Membaca CSV dengan setiap baris sebagai satu dokumen.
    text_column dapat diberi nama kolom; jika tidak, kolom teks dipilih otomatis.
    """
    encodings = ("utf-8-sig", "utf-8", "cp1252")
    last_error = None
    for encoding in encodings:
        try:
            with open(path, "r", encoding=encoding, newline="", errors="strict") as f:
                sample = f.read(8192)
                f.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;|\t")
                except csv.Error:
                    dialect = csv.excel
                reader = csv.DictReader(f, dialect=dialect)
                if not reader.fieldnames:
                    return []

                fieldnames = [name.strip() for name in reader.fieldnames if name is not None]
                if text_column:
                    normalized = {name.lower(): name for name in fieldnames}
                    selected = normalized.get(text_column.lower())
                    if selected is None:
                        raise ValueError(
                            f"Kolom '{text_column}' tidak ditemukan. Kolom tersedia: "
                            + ", ".join(fieldnames)
                        )
                else:
                    preferred = [
                        "text", "content", "isi", "dokumen", "document", "corpus",
                        "review", "description", "message", "body", "title",
                        "berita", "abstrak", "tweet",
                    ]
                    normalized = {name.lower(): name for name in fieldnames}
                    selected = next(
                        (normalized[name] for name in preferred if name in normalized),
                        None,
                    )
                    if selected is None:
                        candidates = []
                        for name in fieldnames:
                            values = []
                            f.seek(0)
                            probe = csv.DictReader(f, dialect=dialect)
                            for probe_row in probe:
                                value = str(probe_row.get(name, "") or "").strip()
                                if value:
                                    values.append(value)
                            if values:
                                candidates.append(
                                    (sum(len(value) for value in values) / len(values),
                                     name)
                                )
                        if candidates:
                            _, selected = max(candidates)

                docs = []
                f.seek(0)
                reader = csv.DictReader(f, dialect=dialect)
                for row_number, row in enumerate(reader, start=2):
                    if max_rows is not None and len(docs) >= max_rows:
                        print(
                            f"[peringatan] CSV dibatasi {max_rows:,} baris "
                            f"dari '{os.path.basename(path)}'. "
                            "Naikkan --csv-max-rows untuk membaca lebih banyak."
                        )
                        break
                    if selected:
                        text = str(row.get(selected, "") or "").strip()
                        if not text:
                            continue
                    else:
                        values = [
                            str(row[name] or "").strip()
                            for name in reader.fieldnames
                            if name is not None and str(row.get(name, "") or "").strip()
                        ]
                        text = " ".join(values).strip()
                        if not text:
                            continue
                    docs.append(
                        [f"{os.path.basename(path)}::row_{row_number}", text]
                    )
                return docs
        except UnicodeDecodeError as e:
            last_error = e
        except csv.Error as e:
            last_error = e

    if last_error:
        raise last_error
    return []


def load_documents(data_dir, csv_text_column=None, csv_max_rows=None):
    """
    Membaca semua dokumen di folder (rekursif): .txt, .docx, dan .csv
    -> [[nama_file, isi], ...]. Bisa juga data_dir berupa satu file.
    Setiap baris CSV diperlakukan sebagai satu dokumen.
    """
    paths = []
    if os.path.isfile(data_dir):
        paths = [data_dir]
    else:
        for root, _, files in os.walk(data_dir):
            for name in files:
                if name.lower().endswith((".txt", ".docx", ".csv")) and not name.startswith("~$"):
                    paths.append(os.path.join(root, name))
    docs = []
    for path in sorted(paths):
        try:
            if path.lower().endswith(".docx"):
                text = read_docx(path)
            elif path.lower().endswith(".csv"):
                csv_docs = read_csv(path, csv_text_column, csv_max_rows)
                docs.extend(
                    [os.path.join(os.path.relpath(path, data_dir), doc_id.split("::", 1)[1])
                     if os.path.isdir(data_dir) else doc_id, text]
                    for doc_id, text in csv_docs
                )
                continue
            else:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
        except Exception as e:
            print(f"[peringatan] gagal membaca {path}: {e}")
            continue
        docs.append([os.path.relpath(path, data_dir) if os.path.isdir(data_dir) else path, text])
    return docs
