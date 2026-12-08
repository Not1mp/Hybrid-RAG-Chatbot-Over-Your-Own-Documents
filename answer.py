from pathlib import Path

from dotenv import load_dotenv
import os
from google import genai
from google.genai import types


PROJECT_FOLDER = Path(__file__).resolve().parent
load_dotenv(PROJECT_FOLDER / ".env")

MODEL_NAME = os.getenv("ANSWER_MODEL", "gemini-3.1-flash-lite")


def gemini_client():
    # Without a timeout a stalled request can hang forever and keep the run locked.
    return genai.Client(http_options=types.HttpOptions(timeout=90_000))  # milliseconds


def usage(response):
    metadata = getattr(response, "usage_metadata", None)
    return {
        "prompt": getattr(metadata, "prompt_token_count", None),
        "output": getattr(metadata, "candidates_token_count", None),
        "total": getattr(metadata, "total_token_count", None),
    }


def answer_with_usage(question, chunks, results, evaluation=False):
    passages = []

    for rank, (score, index) in enumerate(results, start=1):
        chunk = chunks[index]
        source = (
            f"[S{rank}] File: {chunk['file']} | PDF page: {chunk['page']}\n"
            f"{chunk['text']}"
        )
        passages.append(source)

    instructions = """
Answer the exact question using only the provided passages. Be brief.
Check that the evidence matches the subject, time period, units, and
conditions in the question wherever relevant.

Cite each factual claim with the label of a passage that directly
supports it, such as [S1]. Preserve important qualifiers and exceptions.

If passages disagree about the same fact under the same conditions,
identify the conflict using the actual passage labels. Give each version
with its citation and leave the choice to the user.

If the evidence answers only part of the question, give the supported
part and state exactly what is missing. If no part can be answered, say:
"I couldn't find enough information in the provided passages to answer this question."

Before replying, check that each citation supports the claim beside it.
Do not guess, use outside knowledge, or invent citations.
"""

    prompt = (
        instructions
        + "\nQuestion:\n" + question
        + "\n\nPDF passages:\n" + "\n\n".join(passages)
    )

    with gemini_client() as client:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0) if evaluation else None,
        )

    if not response.text:
        raise RuntimeError("Gemini returned an empty answer. Please retry.")

    return response.text, usage(response)


def generate_answer(question, chunks, results):
    text, _ = answer_with_usage(question, chunks, results)
    return text
