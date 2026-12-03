import json
from pathlib import Path

from pypdf import PdfReader


PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = PROJECT_FOLDER / "data"
STORAGE_FOLDER = PROJECT_FOLDER / "storage"

CHUNK_SIZE = 100
OVERLAP = 20


def prepare_data():
    pdf_files = sorted(DATA_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise SystemExit("Put your PDFs inside the data folder first.")

    chunks = []

    for pdf_path in pdf_files:
        print("Reading:", pdf_path.name)
        reader = PdfReader(pdf_path)
        count_before = len(chunks)

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            words = text.split()
            start = 0

            while start < len(words):
                end = start + CHUNK_SIZE

                chunks.append({
                    "id": len(chunks) + 1,
                    "file": pdf_path.name,
                    "page": page_number,
                    "text": " ".join(words[start:end]),
                })

                if end >= len(words):
                    break

                start = end - OVERLAP

        print("Chunks from this PDF:", len(chunks) - count_before)

    if not chunks:
        raise SystemExit("The PDFs contained no extractable text.")

    STORAGE_FOLDER.mkdir(exist_ok=True)
    output = STORAGE_FOLDER / "chunks.json"
    temporary = STORAGE_FOLDER / "chunks.tmp"

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False)

    temporary.replace(output)
    print("Total chunks saved:", len(chunks))


if __name__ == "__main__":
    prepare_data()