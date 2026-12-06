from fastapi import FastAPI, HTTPException
from langsmith import traceable

from answering.service import answer

app = FastAPI(title="NASA Assistant")


@app.get("/")
@traceable(name="NASA Assistant API")
def root() -> dict[str, str]:
    return {"message": "NASA Assistant API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ask")
@traceable(enabled=True, name="Ask Question")
def ask(question: str):
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")

    return answer(question)
