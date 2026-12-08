import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

# Read the passages saved in Step 2.
with open(Path(__file__).resolve().parent / "storage" / "chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

if not chunks:
    print("No chunks found. Run prepare_data.py first.")
else:
    # Make a list containing just the passage text.
    passages = []

    for chunk in chunks:
        passages.append(chunk["text"])

    # Load the model and turn each passage into a list of numbers.
    model = SentenceTransformer("all-MiniLM-L6-v2")
    passage_vectors = model.encode(passages, normalize_embeddings=True)

    # Turn the question into numbers using the same model.
    question = input("Enter your question: ").strip()

    if question:
        question_vector = model.encode(question, normalize_embeddings=True)

        # Compare the question with each passage.
        results = []

        for index, passage_vector in enumerate(passage_vectors):
            score = np.dot(question_vector, passage_vector) #cosin similarity
            results.append((score, index))

        results.sort(reverse=True)

        for score, index in results[:5]:
            chunk = chunks[index]

            print()
            print("File:", chunk["file"])
            print("Page:", chunk["page"])
            print("Chunk:", chunk["id"])
            print("Similarity score:", round(float(score), 3))
            print(chunk["text"])
    else:
        print("Please enter a question.")