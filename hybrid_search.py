import json
import re
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from rank_bm25 import BM25Plus


PROJECT_FOLDER = Path(__file__).resolve().parent
STORAGE = PROJECT_FOLDER / "storage"
CHUNKS_FILE = STORAGE / "chunks.json"
EMBEDDINGS_FILE = STORAGE / "embeddings.npz"

MODEL_NAME = "all-MiniLM-L6-v2"
CANDIDATES = 20
MIN_K = 5
MAX_K = 8
DROP = 0.10


def get_words(text):
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=1)
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def get_vectors(passages):
    if EMBEDDINGS_FILE.exists():
        with np.load(EMBEDDINGS_FILE) as saved:
            same_model = saved["model_name"].item() == MODEL_NAME
            same_text = saved["passages"].tolist() == passages

            if same_model and same_text:
                return saved["vectors"]

    print("Creating PDF embeddings...", flush=True)
    vectors = load_model().encode(
        passages,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Finish writing the new cache before replacing the old one.
    with NamedTemporaryFile(dir=STORAGE, suffix=".npz", delete=False) as temp:
        temp_path = Path(temp.name)

    try:
        np.savez(
            temp_path,
            model_name=MODEL_NAME,
            passages=passages,
            vectors=vectors,
        )
        temp_path.replace(EMBEDDINGS_FILE)
    finally:
        temp_path.unlink(missing_ok=True)

    return vectors


@lru_cache(maxsize=1)
def load_chunks(version):
    with CHUNKS_FILE.open(encoding="utf-8") as file:
        chunks = json.load(file)
    if not chunks:
        raise ValueError("Run prepare_data.py first.")
    return chunks


@lru_cache(maxsize=1)
def keyword_index(version):
    tokens = [get_words(chunk["text"]) for chunk in load_chunks(version)]
    return BM25Plus(tokens), [set(words) for words in tokens]


@lru_cache(maxsize=1)
def passage_vectors(version):
    passages = [chunk["text"] for chunk in load_chunks(version)]
    return np.ascontiguousarray(get_vectors(passages), dtype=np.float32)


def corpus_version():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError("Run prepare_data.py before searching.")

    info = CHUNKS_FILE.stat()
    return info.st_mtime_ns, info.st_size


@lru_cache(maxsize=1)
def load_faiss_index(version):
    import faiss

    vectors = passage_vectors(version)

    # HNSW builds a graph of nearby passage vectors.
    index = faiss.IndexHNSWFlat(vectors.shape[1], 32)
    index.hnsw.efConstruction = 100
    index.hnsw.efSearch = 64
    index.add(vectors)
    return index


def add_rank_points(indices, scores):
    for rank, index in enumerate(indices[:CANDIDATES], start=1):
        scores[index] = scores.get(index, 0.0) + 1 / (60 + rank)


FIXED_MODE = "Hybrid fixed (5)"
DYNAMIC_MODE = "Hybrid dynamic K"


BM25_MODE = "BM25+ only (5)"
FAISS_MODE = "FAISS only (5)"
REWRITE_DYNAMIC = "Rewrite + dynamic hybrid"
METHODS = [BM25_MODE, FAISS_MODE, FIXED_MODE, DYNAMIC_MODE, REWRITE_DYNAMIC]
REWRITE_MODES = (REWRITE_DYNAMIC,)


@lru_cache(maxsize=64)
def keyword_results(question, version):
    words = get_words(question)
    bm25, word_sets = keyword_index(version)
    scores = bm25.get_scores(words)
    query_words = set(words)
    matches = []
    for index, passage_words in enumerate(word_sets):
        if query_words.intersection(passage_words):
            matches.append((float(scores[index]), index))
    matches.sort(reverse=True)
    return matches[:CANDIDATES]


@lru_cache(maxsize=64)
def semantic_results(question, version):
    vector = load_model().encode(question, normalize_embeddings=True)
    vector = np.ascontiguousarray(vector, dtype=np.float32)
    index = load_faiss_index(version)
    distances, indices = index.search(vector.reshape(1, -1), min(CANDIDATES, index.ntotal))
    matches = []
    for distance, chunk_index in zip(distances[0], indices[0]):
        if chunk_index >= 0:
            matches.append((1 / (1 + float(distance)), int(chunk_index)))
    return vector, matches


def search_with_query(search_query, method, version, fresh=False, top_k=None):
    # Bypass per-question caches during benchmarks; keep the indexes warm.
    keywords_for = keyword_results.__wrapped__ if fresh else keyword_results
    semantic_for = semantic_results.__wrapped__ if fresh else semantic_results
    chunks = load_chunks(version)
    if method not in METHODS:
        raise ValueError("Unknown retrieval method.")
    if not get_words(search_query):
        return chunks, []

    if method == BM25_MODE:
        return chunks, keywords_for(search_query, version)[:top_k or MIN_K]
    query_vector, dense = semantic_for(search_query, version)
    if method == FAISS_MODE:
        return chunks, dense[:top_k or MIN_K]

    combined = {}
    keywords = keywords_for(search_query, version)
    add_rank_points([index for score, index in keywords], combined)
    add_rank_points([index for score, index in dense], combined)
    ranked = sorted(combined, key=lambda index: (combined[index], index), reverse=True)
    if top_k:  # ranking metrics need a plain top-k list
        return chunks, [(combined[index], index) for index in ranked[:top_k]]
    results = [(combined[index], index) for index in ranked[:MAX_K]]
    selected = results[:MIN_K]
    if method in (DYNAMIC_MODE, REWRITE_DYNAMIC) and len(results) > MIN_K:
        # BM25-only candidates also have stored embeddings.
        vectors = passage_vectors(version)
        previous = None
        for position in range(MIN_K - 1, len(results)):
            score, index = results[position]
            distance = float(np.sum((vectors[index] - query_vector) ** 2))
            similarity = 1 / (1 + distance)
            if previous is not None:
                if similarity <= previous * (1 - DROP):
                    break
                selected.append(results[position])
            previous = similarity
    return chunks, selected


def retrieval_query(question, method):
    question = question.strip()
    if method in REWRITE_MODES and get_words(question):
        from query_rewrite import rewrite_query
        return rewrite_query(question)
    return question


def hybrid_search(question, method=DYNAMIC_MODE):
    query = retrieval_query(question, method)
    return search_with_query(query, method, corpus_version())
