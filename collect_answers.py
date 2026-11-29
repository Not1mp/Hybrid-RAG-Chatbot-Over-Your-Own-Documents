import json
from pathlib import Path

from hybrid_search import hybrid_search
from answer import generate_answer


# Read the published questions.
with open("evaluation/qasper-dev-v0.3.json", encoding="utf-8") as file:
    dataset = json.load(file)

# Use the PDF filename to find the matching paper in QASPER.
pdf_files = list(Path("data").glob("*.pdf"))

if len(pdf_files) != 1:
    raise SystemExit("For this first run, keep exactly one PDF inside data.")

pdf = pdf_files[0]
paper_id = pdf.stem  # Filename without ".pdf"

if paper_id not in dataset:
    raise SystemExit("Rename the PDF using its exact ID from the development JSON.")

paper = dataset[paper_id]
output_file = Path("evaluation") / f"{paper_id}_answers.json"

# Load previous answers so restarting does not repeat completed questions.
saved_answers = {}

if output_file.exists():
    with open(output_file, encoding="utf-8") as file:
        saved_answers = json.load(file)

print("Paper:", paper["title"])
print("Number of questions:", len(paper["qas"]))

for item in paper["qas"]:
    question_id = item["question_id"]
    question = item["question"]

    if question_id in saved_answers:
        continue

    print("\nQuestion:", question)
    chunks, results = hybrid_search(question)

    if not results:
        raise SystemExit("No passages found. Check the PDF and run prepare_data.py.")

    if any(chunk["file"] != pdf.name for chunk in chunks):
        raise SystemExit("The saved chunks are from another PDF. Run prepare_data.py.")

    answer = generate_answer(question, chunks, results)
    print("Chatbot answer:", answer)

    # Your answer.py can return a timeout or busy message.
    # Keep those separate from real answers, including genuine refusals.
    if not answer or answer.startswith(("The answer request timed out",
                                        "Groq's request limit",
                                        "Gemini is busy")):
        print("Request failed. Run this script again later to retry this question.")
        break

    saved_answers[question_id] = {
        "paper_id": paper_id,
        "question": question,
        "chatbot_answer": answer
    }

    # Save after each answer so completed work survives an interruption.
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(saved_answers, file, indent=4, ensure_ascii=False)

print("\nAnswers saved:", len(saved_answers))
print("Output file:", output_file)