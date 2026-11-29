from google import genai
from dotenv import load_dotenv
from google.genai import errors

load_dotenv()


def generate_answer(question, chunks, hybrid_results):
    passages = ""

    # Give each retrieved passage a label: [S1], [S2], and so on.
    for rank, (score, index) in enumerate(hybrid_results[:5], start=1):
        chunk = chunks[index]
        label = f"[S{rank}]"
        passages += label + " " + chunk["text"] + "\n\n"

    instructions = """
Answer the question using only the passages below.
After each factual statement, give its source label, such as [S1].
If only part of the question is answered, say which part is missing.
If the passages contain no answer, say: I couldn't find this in the documents
do not halusinate ans .
"""

    prompt = instructions + "\nQuestion: " + question
    prompt += "\n\nPassages:\n" + passages

    client = genai.Client()
    try:
        response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt
        )
        return response.text

    except errors.ServerError as error:
        if error.code == 503:
            return "Gemini is busy. Please try again in a few minutes."
        raise