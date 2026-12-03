# Hybrid RAG Chatbot for Multi-PDF Question Answering

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from your own PDFs and cites the **file and page** for every claim. It combines keyword search (BM25+) with semantic search (FAISS), merges the rankings with Reciprocal Rank Fusion, and uses a **Dynamic Top-K** rule to decide how many chunks to send to the LLM.

The app also includes an evaluation screen that compares **Fixed Top-5** against **Dynamic Top-K** using an LLM-as-a-Judge.

## Features

- **Multi-PDF question answering** with page-level source citations such as `[S1]`
- **Hybrid retrieval:** BM25+ keyword search and `all-MiniLM-L6-v2` embeddings searched through a FAISS HNSW index
- **Reciprocal Rank Fusion (RRF)** to merge the keyword and semantic rankings
- **Dynamic Top-K:** picks 5 to 8 chunks per question based on similarity, instead of a fixed number
- **Grounded answers:** the LLM is told to use only the retrieved passages, state what is missing, and flag conflicting sources
- **Evaluation framework** (Streamlit) with Correct / Partial / Incorrect grading and a reference-page retrieval check
- **Embedding cache:** embeddings are saved to disk and rebuilt only when the PDFs or the model change

## How it works

```
PDFs ──► prepare_data.py ──► storage/chunks.json
                                   │
                                   ▼
Question ──► BM25+ ranking ─┐
                            ├─► RRF fusion ─► Fixed Top-5 or Dynamic Top-K ─► Gemini ─► Cited answer
Question ──► FAISS HNSW ────┘
```

1. **Chunking** (`prepare_data.py`): each PDF page is split into chunks of 100 words with a 20-word overlap. Each chunk keeps its file name and page number.
2. **Keyword search:** BM25+ scores every chunk that shares at least one word with the question. The top 20 are kept.
3. **Semantic search:** the question is embedded with `all-MiniLM-L6-v2`, and FAISS (HNSW index) returns the 20 nearest chunks.
4. **Fusion:** both lists are merged with RRF (`1 / (60 + rank)`), and the top 8 chunks are kept.
5. **Choosing K:**
   - **Fixed Top-5:** always uses the first 5 chunks.
   - **Dynamic Top-K:** starts with 5 chunks and keeps adding chunks, up to 8, as long as the similarity score does not drop by more than 10% from the previous chunk. Similarity is `1 / (1 + squared L2 distance)`.
6. **Answer generation** (`answer.py`): the chunks are sent to Gemini with instructions to answer only from the passages and cite them.

## Evaluation results

Tested on a set of 30 questions, graded by an LLM judge against expected answers.

| Metric | Fixed Top-5 | Dynamic Top-K |
|---|---|---|
| Fully correct | 27/30 (90.0%) | 29/30 (96.7%) |
| Partial | 1 | 0 |
| Incorrect | 2 | 1 |
| Average chunks used | 5.00 | 7.07 |
| Reference page retrieved | 19/23 | 20/23 |

**Notes on these results:**

- The test set is small (30 questions), so the gap is a promising signal and not a statistically significant result.
- Dynamic Top-K uses more chunks on average (7.07 vs 5.00), so part of the gain may come from giving the LLM more context. A Fixed Top-7 baseline would help separate the two effects.
- The judge is an LLM, so its grades can be imperfect.

![alt text](image.png)

## Tech stack

Python, pypdf, Sentence-Transformers, FAISS, Rank-BM25, NumPy, Streamlit, Google Gemini API

## Project structure

```
.
├── app.py               # Streamlit app: "Ask a question" and "Evaluate CSV" screens
├── prepare_data.py      # Reads PDFs from data/ and writes storage/chunks.json
├── hybrid_search.py     # BM25+ + FAISS HNSW + RRF, Fixed and Dynamic Top-K
├── answer.py            # Builds the prompt and calls Gemini
├── search.py            # Standalone BM25-only search (command line)
├── semantic_search.py   # Standalone embedding-only search (command line)
├── read_pdf.py          # Prints the text extracted from one PDF (for checking)
├── data/                # Put your PDFs here
└── storage/             # Generated: chunks.json, embeddings.npz
```

`search.py` and `semantic_search.py` are simple single-method versions used while building the project. `hybrid_search.py` is the one the app uses.

## Setup

**1. Clone the repository**

```bash
git clone https://github.com/Not1mp/Hybrid-RAG-Chatbot-Over-Your-Own-Documents.git
cd <Hybrid-RAG-Chatbot-Over-Your-Own-Documents>
```

**2. Install dependencies** (Python 3.10 or newer is recommended)

```bash
pip install pypdf sentence-transformers rank-bm25 faiss-cpu numpy streamlit google-genai python-dotenv
```

**3. Add your Gemini API key**

Create a file named `.env` in the project folder:

```
GEMINI_API_KEY=your_api_key_here
```

You can get a key from [Google AI Studio](https://aistudio.google.com/). Never commit this file.

**4. Add your PDFs**

Create a `data/` folder and put your PDF files inside it.

**5. Create the chunks**

```bash
python prepare_data.py
```

**6. Run the app**

```bash
streamlit run app.py
```

The first search creates the embeddings and caches them in `storage/embeddings.npz`, so it takes longer than later searches. If you add or change PDFs, run `prepare_data.py` again.

## Usage

### Ask a question

Open **Ask a question** in the sidebar, choose **Fixed top 5** or **Dynamic K**, and type your question. The answer is shown with expandable source passages that list the file and PDF page of each citation.

### Evaluate Fixed vs Dynamic Top-K

Open **Evaluate CSV** in the sidebar and upload a CSV with these columns:

| Column | Meaning |
|---|---|
| `id` | Unique question ID |
| `source_pdf` | File name of the PDF that contains the answer |
| `category` | Question type, for example `not_in_document` or `false_premise` (the grader handles these differently from normal answerable questions) |
| `question` | The test question |
| `expected_answer` | The correct answer, or the expected refusal or correction |
| `reference` | Where the answer is located; it must contain `PDF p.<number>` (for example `Law 1.1, PDF p.6`) for the page-retrieval check |

Example row:

```csv
id,source_pdf,category,question,expected_answer,reference
1,rules.pdf,answerable,What is the maximum team size?,The maximum team size is 11 players.,"Law 3.1, PDF p.12"
```

Choose to compare both methods or run one, run the first question or all questions, and download the results as a CSV. Evaluation can be paused and resumed, because generated answers and grades are kept in the session. If two methods retrieve identical passages in identical order, the answer and grade are reused so that random generation does not decide a tie.

## Limitations

- Text is extracted with `pypdf`, so scanned PDFs without a text layer are not supported.
- Chunks are word-based and do not follow headings, tables, or paragraph boundaries.
- The same Gemini model is used for answering and for grading, which can favor its own style of answer.
- The evaluation set is small and limited to the documents tested.

## Future improvements

- Add a Fixed Top-7 baseline to compare against Dynamic Top-K at a similar context size
- Use a different model for judging than for answering, and check a sample of judge grades by hand
- Add a cross-encoder re-ranker
- Add OCR support for scanned PDFs
- Use structure-aware chunking

## Author

**Aalok Kumar**, B.Tech in Information Technology, NIT Kurukshetra
[GitHub](https://github.com/<your-username>) | [LinkedIn](https://www.linkedin.com/in/<your-profile>)
