import json
from pathlib import Path
import re
from rank_bm25 import BM25Plus

# Turn text into lowercase words so "LSTM" and "lstm" match.
def get_words(text):
    return re.findall(r"\w+", text.lower())


# Read the chunks you saved in Step 2.
with open(Path(__file__).resolve().parent / "storage" / "chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Keep the words for each chunk in the same order as the chunks.
chunk_words = []

for chunk in chunks:
    words = get_words(chunk["text"])
    chunk_words.append(words)

if not any(chunk_words):
    print("No searchable words found. Check storage/chunks.json.")
else:
    search_model = BM25Plus(chunk_words)

    question = input("Enter your question: ")
    question_words = get_words(question)

    scores = search_model.get_scores(question_words)

    # Keep only chunks that contain at least one word from the question.
    results = []

    for index, words in enumerate(chunk_words):
        for word in question_words:
            if word in words:
                results.append((scores[index], index))
                break

    # Each result contains (score, index). Highest scores come first.
    results.sort(reverse=True)

    if not results:
        print("No matching words found in the PDF.")

    for score, index in results[:5]:  # currently showing the top 5 results
        chunk = chunks[index]

        print()
        print("File:", chunk["file"])
        print("Page:", chunk["page"])
        print("Chunk:", chunk["id"])
        print(chunk["text"])