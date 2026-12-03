import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from rank_bm25 import BM25Plus
from sentence_transformers import SentenceTransformer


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
def load_search_data(version):
    # The version changes when prepare_data.py writes a new chunks file.
    with CHUNKS_FILE.open(encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found. Run prepare_data.py first.")

    passages = [chunk["text"] for chunk in chunks]
    tokenized = [get_words(text) for text in passages]
    bm25 = BM25Plus(tokenized)
    word_sets = [set(words) for words in tokenized]
    vectors = np.ascontiguousarray(get_vectors(passages), dtype=np.float32)

    return chunks, bm25, word_sets, vectors


def corpus_version():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError("Run prepare_data.py before searching.")

    info = CHUNKS_FILE.stat()
    return info.st_mtime_ns, info.st_size


@lru_cache(maxsize=1)
def load_faiss_index(version):
    import faiss

    chunks, bm25, word_sets, vectors = load_search_data(version)

    # HNSW builds a graph of nearby passage vectors.
    index = faiss.IndexHNSWFlat(vectors.shape[1], 32)
    index.hnsw.efConstruction = 100
    index.hnsw.efSearch = 64
    index.add(vectors)
    return index


def add_rank_points(indices, scores):
    for rank, index in enumerate(indices[:CANDIDATES], start=1):
        scores[index] = scores.get(index, 0.0) + 1 / (60 + rank)


FIXED_MODE = "Fixed top 5"
DYNAMIC_MODE = "Dynamic K"


@lru_cache(maxsize=32)
def rank_question(question, version):
    chunks, bm25, word_sets, vectors = load_search_data(version)

    words = get_words(question)
    if not words:
        return [], []

    # 1. Find chunks that contain words from the question.
    keyword_scores = bm25.get_scores(words)
    question_words = set(words)
    keyword_indices = []

    for index, passage_words in enumerate(word_sets):
        if question_words.intersection(passage_words):
            keyword_indices.append(index)

    keyword_indices.sort(
        key=lambda index: (keyword_scores[index], index),
        reverse=True,
    )

    # 2. Use FAISS to find chunks close to the question embedding.
    query_vector = load_model().encode(
        question,
        normalize_embeddings=True,
    )
    query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)

    faiss_index = load_faiss_index(version)
    limit = min(CANDIDATES, len(chunks))

    distances, indices = faiss_index.search(
        query_vector.reshape(1, -1),
        limit,
    )

    semantic_indices = []
    distance_by_index = {}

    for index, distance in zip(indices[0], distances[0]):
        index = int(index)
        if index >= 0:
            semantic_indices.append(index)
            distance_by_index[index] = float(distance)

    # 3. Combine the keyword ranking and FAISS ranking.
    combined = {}
    add_rank_points(keyword_indices, combined)
    add_rank_points(semantic_indices, combined)

    ranked_indices = sorted(
        combined,
        key=lambda index: (combined[index], index),
        reverse=True,
    )

    # Both modes use this same list. Only the stopping point changes.
    results = []
    similarities = []

    for index in ranked_indices[:MAX_K]:
        if index in distance_by_index:
            distance = distance_by_index[index]
        else:
            # BM25 can bring in a chunk outside the FAISS shortlist.
            # Calculate its squared L2 distance using the same embeddings.
            difference = vectors[index] - query_vector
            distance = float(np.sum(difference ** 2))

        # A smaller distance gives a larger similarity score.
        similarity = 1.0 / (1.0 + distance)

        results.append((combined[index], index))
        similarities.append(similarity)

    return results, similarities


def hybrid_search(question, method=DYNAMIC_MODE):
    version = corpus_version()
    chunks, bm25, word_sets, vectors = load_search_data(version)
    results, similarities = rank_question(question.strip(), version)

    if method == FIXED_MODE:
        return chunks, results[:MIN_K]

    if method != DYNAMIC_MODE:
        raise ValueError("Choose Fixed top 5 or Dynamic K.")

    # Start with up to 5 chunks. With fewer than 5, this returns all of them.
    selected = results[:MIN_K]

    for position in range(MIN_K, len(results)):
        previous = similarities[position - 1]
        current = similarities[position]

        if current <= previous * (1 - DROP):
            break

        selected.append(results[position])

    return chunks, selected