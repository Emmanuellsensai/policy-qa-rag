"""Ask the model for a cited answer, then verify every citation against the policy text.

An answer is only returned if at least one citation is proven word for word.
Otherwise the service refuses.
"""
import logging

import anthropic
from pydantic import BaseModel

from .documents import Chunk, normalise

log = logging.getLogger("policy_qa")

REFUSAL = "The policy documents do not contain information about this."

SYSTEM_PROMPT = """You answer employee questions for Kestrel Nova Ltd using ONLY the policy sections in <sources>.

Rules:
1. If the sources contain the answer, set answered=true and answer in short, plain language. Include the exact \
numbers, limits and deadlines. If the question needs a small calculation, do it and show the result.
2. Back every fact with a citation: the source's doc_id, its section number, and a quote copied exactly from that \
section (one full sentence or bullet line). If you use more than one document, cite each one.
3. If the sources do not contain the answer, set answered=false, citations=[], and answer exactly: \
"The policy documents do not contain information about this." Never guess or use outside knowledge.
4. If only part of the question is covered, answer that part and say which part the policies do not cover."""


class Citation(BaseModel):
    doc_id: str
    section: str
    quote: str


class ModelAnswer(BaseModel):
    answered: bool
    answer: str
    citations: list[Citation]


class AnswerError(Exception):
    """The model could not produce an answer. The API turns this into HTTP 500."""


def format_sources(chunks: list[Chunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(f'<source doc_id="{c.doc_id}" section="{c.section}" title="{c.doc_title}: {c.heading}">\n'
                     f"{c.text}\n</source>")
    return "<sources>\n" + "\n\n".join(parts) + "\n</sources>"


class Answerer:
    def __init__(self, chunks: list[Chunk], model: str, timeout_seconds: float):
        self.chunks = chunks
        self.model = model
        # One automatic retry, so the worst case (2 x 25 s) stays under the 60 s limit.
        self.client = anthropic.Anthropic(timeout=timeout_seconds, max_retries=1)

    def answer(self, question: str, chunks: list[Chunk]) -> dict:
        result = self.ask_model(question, chunks)
        if result.answered:
            citations = self.verified_citations(result.citations)
            if citations:
                return {"answered": True, "answer": result.answer.strip(), "citations": citations}
            log.warning("Refusing: no citation could be verified for %r", question)
        return {"answered": False, "answer": REFUSAL, "citations": []}

    def ask_model(self, question: str, chunks: list[Chunk]) -> ModelAnswer:
        try:
            response = self.client.messages.parse(
                model=self.model,
                max_tokens=4000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": f"{format_sources(chunks)}\n\n<question>{question}</question>"}],
                output_format=ModelAnswer,
            )
        except anthropic.APIError as error:
            raise AnswerError(f"Language model request failed ({type(error).__name__}).") from error
        if response.parsed_output is None:
            raise AnswerError("Language model returned no usable answer.")
        return response.parsed_output

    def verified_citations(self, citations: list[Citation]) -> list[dict]:
        """Keep only citations whose quote really appears in the policy, without duplicates."""
        verified = []
        for citation in citations:
            checked = self.check_citation(citation)
            if checked and checked not in verified:
                verified.append(checked)
        return verified

    def check_citation(self, citation: Citation) -> dict | None:
        """Find the quote in the cited section, or in another section of the same document.

        Returns the citation (with the section number corrected if needed), or None if the
        quote does not appear anywhere in that document.
        """
        doc_id = citation.doc_id.removesuffix(".md").strip()
        section = citation.section.strip().rstrip(".")
        quote = normalise(citation.quote)
        if not quote:
            return None

        for chunk in self.chunks:
            if chunk.doc_id == doc_id and chunk.section == section and quote in normalise(chunk.text):
                return {"doc_id": doc_id, "section": section, "quote": citation.quote.strip()}

        for chunk in self.chunks:
            if chunk.doc_id == doc_id and quote in normalise(chunk.text):
                return {"doc_id": doc_id, "section": chunk.section, "quote": citation.quote.strip()}

        log.warning("Dropped unverifiable citation %s#%s: %r", doc_id, section, citation.quote)
        return None
