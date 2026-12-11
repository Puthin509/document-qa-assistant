"""Build the grounded chat prompt used for document questions."""

REFUSAL_SENTENCE = "I could not find this in the provided documents."


def build_prompt(question: str, chunks: list[dict[str, object]]) -> list[dict[str, str]]:
    """Format retrieved evidence and a strict answer policy for Ollama."""
    context = "\n\n".join(str(chunk["text"]) for chunk in chunks)
    system_message = (
        "Answer ONLY from the provided context. Check every evidence passage for a direct answer; "
        "if one answers the question, state that fact directly and do not claim the information is missing. "
        "Refuse only when no passage supports an answer. If the context does not contain the answer, "
        f'reply exactly "{REFUSAL_SENTENCE}" Do not add any other text to that refusal. '
        "Return exactly one concise sentence that answers the question. Synthesize the evidence; "
        "do not quote or list passages. Return no heading, citation marker, or source filename; "
        "sources are displayed separately. Do not use outside knowledge."
    )
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": f"Evidence:\n{context}\n\nQuestion: {question}"},
    ]
