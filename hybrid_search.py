import json
import re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Plus
from sentence_transformers import SentenceTransformer
from functools import lru_cache

from answer import generate_answer


def add_rank_points(results, combined_scores):
    rank = 1

    for score, index in results[:20]:
        if index not in combined_scores:
            combined_scores[index] = 0

        combined_scores[index] += 1 / (60 + rank)
        rank += 1
@lru_cache(maxsize=1)
def load_model(model_name):
    print("Loading the embedding model...", flush=True)
    return SentenceTransformer(model_name)

def hybrid_search(question):
    # Read the saved PDF chunks.
    with open("storage/chunks.json", "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No chunks found. Run prepare_data.py first.")
        return chunks, []

    question_words = re.findall(r"\w+", question.lower())

    if not question_words:
        print("Please enter a question containing words.")
        return chunks, []

    # Prepare the text for both searches.
    passages = []
    chunk_words = []

    for chunk in chunks:
        text = chunk["text"]
        passages.append(text)
        chunk_words.append(re.findall(r"\w+", text.lower()))

    # Part 1: Keyword search
    keyword_results = []

    if any(chunk_words):
        bm25 = BM25Plus(chunk_words)
        keyword_scores = bm25.get_scores(question_words)

        for index, words in enumerate(chunk_words):
            for word in question_words:
                if word in words:
                    keyword_results.append((keyword_scores[index], index))
                    break

    keyword_results.sort(reverse=True)

    # Part 2: Semantic search
    model_name = "all-MiniLM-L6-v2"
    model = load_model(model_name)

    cache_file = Path("storage/embeddings.npz")
    passage_vectors = None

    # Try to use the embeddings saved during an earlier search.
    if cache_file.exists():
        with np.load(cache_file) as saved:
            same_model = saved["model_name"].item() == model_name
            same_passages = saved["passages"].tolist() == passages

            if same_model and same_passages:
                passage_vectors = saved["vectors"]

    # Create embeddings if this is the first run or the passages changed.
    if passage_vectors is None:
        print("Creating PDF embeddings...", flush=True)

        passage_vectors = model.encode(passages, normalize_embeddings=True)

        np.savez(
            cache_file,
            model_name=model_name,
            passages=passages,
            vectors=passage_vectors
        )
    else:
        print("Using saved PDF embeddings.", flush=True)

    # Each new question needs its own embedding.
    question_vector = model.encode(question, normalize_embeddings=True)

    semantic_results = []

    for index, vector in enumerate(passage_vectors):
        score = np.dot(question_vector, vector)
        semantic_results.append((score, index))

    semantic_results.sort(reverse=True)

    # Part 3: Combine the two rankings.
    combined_scores = {}
    add_rank_points(keyword_results, combined_scores)
    add_rank_points(semantic_results, combined_scores)

    hybrid_results = []

    for index, score in combined_scores.items():
        hybrid_results.append((score, index))

    hybrid_results.sort(reverse=True)
    return chunks, hybrid_results


# This section runs when you type: python hybrid_search.py
if __name__ == "__main__":
    question = input("Enter your question: ").strip()
    chunks, results = hybrid_search(question)

    if results:
        print("\nHybrid search results")

        for rank, (score, index) in enumerate(results[:5], start=1):
            chunk = chunks[index]

            print(f"\n[S{rank}]")
            print("File:", chunk["file"])
            print("Page:", chunk["page"])
            print("Chunk:", chunk["id"])
            print(chunk["text"])

        answer = generate_answer(question, chunks, results)
        print("\nAnswer:", answer)