from functools import lru_cache

from google import genai
from google.genai import types

from answer import MODEL_NAME, usage  # Also loads the project's .env file.


def rewrite_with_usage(question):
    instructions = (
        "Rewrite the user's question as one concise PDF search query. "
        "Preserve all requested facts, names, numbers, dates, units, negations and conditions. "
        "Use clearer wording where helpful. If already clear, repeat it. "
        "Do not answer, guess facts, resolve unknown entities or add commentary. "
        "Return only the search query."
    )
    with genai.Client() as client:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
                temperature=0,
            ),
        )
    query = (response.text or "").strip()
    if not query:
        raise ValueError("The rewrite was empty. Retry this question.")
    return query, usage(response)


@lru_cache(maxsize=128)
def rewrite_query(question):
    query, _ = rewrite_with_usage(question)
    return query
