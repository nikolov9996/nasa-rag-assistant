from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langchain_postgres.chat_message_histories import PostgresChatMessageHistory
from pydantic import BaseModel

from chat.database import CHAT_HISTORY_TABLE, get_app_connection

AGENT_NAME_ASSISTANT = "nasa_assistant"


class ChatMessageResponse(BaseModel):
    id: UUID
    content: str
    type: str
    name: str


def load_messages(chat_id: UUID) -> list[ChatMessageResponse]:
    with get_app_connection() as app_connection:
        history = PostgresChatMessageHistory(
            CHAT_HISTORY_TABLE, str(chat_id), sync_connection=app_connection
        )

        messages = history.get_messages()

        return [
            ChatMessageResponse(
                id=UUID(message.id),
                content=str(message.content),
                type=message.type,
                name=str(message.name),
            )
            for message in messages
        ]


def append_turn(
    chat_id: UUID,
    user_message: str,
    assistant_message: str,
    idempotency_key: UUID,
):
    with get_app_connection() as app_connection:
        history = PostgresChatMessageHistory(
            CHAT_HISTORY_TABLE, str(chat_id), sync_connection=app_connection
        )
        message_id_human = uuid4()
        message_id_assistant = uuid4()

        history.add_messages(
            [
                HumanMessage(
                    content=user_message,
                    id=str(message_id_human),
                    name="user",
                    additional_kwargs={"idempotency_key": str(idempotency_key)},
                ),
                AIMessage(
                    content=assistant_message,
                    id=str(message_id_assistant),
                    name=AGENT_NAME_ASSISTANT,
                    additional_kwargs={"idempotency_key": str(idempotency_key)},
                ),
            ]
        )
