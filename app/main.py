"""FastAPI backend for the Python RAG assistant."""
from fastapi import FastAPI
from pydantic import BaseModel

from rag.agent import agent

app = FastAPI(title="Python RAG Assistant")


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]
    grade: str
    retries: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    result = agent.invoke({
        "question": req.question,
        "chunks": [],
        "grade": "",
        "retry_count": 0,
        "answer": "",
    })
    return QueryResponse(
        question=req.question,
        answer=result["answer"],
        sources=result.get("chunks", []),
        grade=result.get("grade", ""),
        retries=result.get("retry_count", 0),
)

    