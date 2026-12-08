from pathlib import Path
from pypdf import PdfReader

file_name = "notes.pdf"
reader = PdfReader(Path(__file__).resolve().parent / "data" / file_name)

print("Total pages:", len(reader.pages))

page_number = 1

for page in reader.pages:
    text = page.extract_text()

    print("File:", file_name)
    print("Page:", page_number)

    if text:
        print(text)
    else:
        print("No text found on this page.")

    print()
    page_number = page_number + 1