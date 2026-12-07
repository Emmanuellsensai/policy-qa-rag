"""HTTP API: GET /health and POST /ask, as defined in API_CONTRACT.md."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import config
from .answerer import AnswerError, Answerer
from .documents import load_chunks
from .retriever import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("policy_qa")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class PolicyAssistant:
    """Retrieval plus answering. Built once when the server starts."""

    def __init__(self):
        chunks = load_chunks(config.POLICY_DIR)
        self.retriever = Retriever(chunks, config.EMBEDDING_MODEL, config.EMBEDDING_CACHE)
        self.answerer = Answerer(chunks, config.LLM_MODEL, config.LLM_TIMEOUT_SECONDS)
        log.info("Loaded %d policy sections", len(chunks))

    def ask(self, question: str) -> dict:
        sections = self.retriever.search(question, config.TOP_K)
        log.info("Retrieved: %s", ", ".join(s.key for s in sections))
        return self.answerer.answer(question, sections)


def create_app(assistant=None) -> FastAPI:
    """Build the app. Tests pass in a fake assistant; normally the real one is created at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.assistant = assistant or PolicyAssistant()
        yield

    app = FastAPI(title="Kestrel Nova Policy Q&A", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        return JSONResponse(status_code=422, content={"error": "question must be a string of 1 to 1000 characters"})

    @app.exception_handler(Exception)
    async def internal_error(request, error):
        log.exception("Unexpected error")
        return JSONResponse(status_code=500, content={"error": "internal error"})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/ask")
    def ask(body: AskRequest):
        if not body.question.strip():
            return JSONResponse(status_code=422, content={"error": "question must not be empty"})
        try:
            result = app.state.assistant.ask(body.question)
        except AnswerError as error:
            log.error("%s", error)
            return JSONResponse(status_code=500, content={"error": str(error)})
        return {"question": body.question, **result}

    return app


app = create_app()
