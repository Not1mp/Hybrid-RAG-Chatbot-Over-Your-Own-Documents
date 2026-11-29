import json
from pathlib import Path

from pypdf import PdfReader


data_folder = Path("data")
storage_folder = Path("storage")

chunk_size = 100
overlap = 20
chunks = []

# Find the PDFs in the data folder.
pdf_files = sorted(data_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF files found. Put your PDFs inside the data folder.")
    raise SystemExit

for pdf_path in pdf_files:
    print("Reading:", pdf_path.name)
    reader = PdfReader(pdf_path)
    count_before = len(chunks)

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        words = text.split()
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            chunk = {
                "id": len(chunks) + 1,
                "file": pdf_path.name,
                "page": page_number,
                "text": chunk_text
            }

            chunks.append(chunk)

            if end >= len(words):
                break

            start = end - overlap

    print("Chunks from this PDF:", len(chunks) - count_before)

# Save after all PDFs have been read.
if chunks:
    storage_folder.mkdir(exist_ok=True)

    with open(storage_folder / "chunks.json", "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("Total chunks saved:", len(chunks))
else:
    print("No readable text found. Check whether you can select text in your PDFs.")