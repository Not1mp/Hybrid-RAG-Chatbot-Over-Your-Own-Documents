"""SQLite checkpoints for a local Streamlit project."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import hybrid_search as search
from answer import MODEL_NAME

ROOT = Path(__file__).resolve().parent
DB = ROOT / "evaluation" / "runs.sqlite3"


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def settings(judge, methods):
    from prepare_data import CHUNK_SIZE, OVERLAP
    scripts = ["hybrid_search.py", "answer.py", "query_rewrite.py", "benchmark.py", "app.py", "run_store.py"]
    return {
        "methods": methods, "fixed_k": search.MIN_K, "max_k": search.MAX_K, "drop": search.DROP,
        "candidates": search.CANDIDATES, "encoder": search.MODEL_NAME, "answer_model": MODEL_NAME,
        "rewrite_model": MODEL_NAME, "judge": judge, "temperature": 0,
        "configured_chunk_words": CHUNK_SIZE, "configured_overlap": OVERLAP,
        "chunks_sha256": fingerprint([search.CHUNKS_FILE]),
        "code_sha256": fingerprint([ROOT / name for name in scripts]),
    }


@contextmanager
def database():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=20)
    try:
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, created TEXT, name TEXT, config TEXT, questions TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS entries (run INTEGER, q TEXT, method TEXT, data TEXT, PRIMARY KEY(run,q,method))")
            con.execute("CREATE TABLE IF NOT EXISTS reviews (run INTEGER, q TEXT, method TEXT, note TEXT, PRIMARY KEY(run,q,method))")
            yield con
    finally:
        con.close()


def create_run(name, config, questions):
    with database() as con:
        cursor = con.execute("INSERT INTO runs(created,name,config,questions) VALUES (?,?,?,?)",
                             (datetime.now(timezone.utc).isoformat(timespec="seconds"), name,
                              json.dumps(config), json.dumps(questions)))
        return cursor.lastrowid


def history():
    with database() as con:
        return con.execute("SELECT id,created,name FROM runs ORDER BY id DESC").fetchall()


def load_run(run):
    with database() as con:
        config, questions = con.execute("SELECT config,questions FROM runs WHERE id=?", (run,)).fetchone()
        saved = {}
        for q, method, data in con.execute("SELECT q,method,data FROM entries WHERE run=?", (run,)):
            saved.setdefault(q, {})[method] = json.loads(data)
        reviews = {(q, method): note for q, method, note in con.execute(
            "SELECT q,method,note FROM reviews WHERE run=?", (run,))}
    return json.loads(config), json.loads(questions), saved, reviews


def checkpoint(run, q, method, item):
    with database() as con:
        con.execute("INSERT OR REPLACE INTO entries VALUES (?,?,?,?)",
                    (run, q, method, json.dumps(item, ensure_ascii=False)))


def save_review(run, q, method, note):
    with database() as con:
        con.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?)", (run,q,method,note))
