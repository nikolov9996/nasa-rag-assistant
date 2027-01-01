from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field

from answering.service import answer
from chat.history import append_turn

app = FastAPI(title="NASA Assistant")


class ChatMessageRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1)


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


@app.post("/chats/{chat_id}/messages")
def send_message(
    chat_id: UUID,
    body: ChatMessageRequest,
    idempotency_key: Annotated[UUID, Header()],
):
    answer_message = answer(body.message)

    append_turn(chat_id, body.message, answer_message, idempotency_key=idempotency_key)

    return {"chat_id": str(chat_id), "answer": answer_message}
