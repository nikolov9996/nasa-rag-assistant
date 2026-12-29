from uuid import UUID

from langchain_core.messages import BaseMessage
from langchain_postgres.chat_message_histories import PostgresChatMessageHistory

from chat.database import CHAT_HISTORY_TABLE, get_app_connection


def load_messages(conversation_id: UUID) -> list[BaseMessage]:
    with get_app_connection() as app_connection:
        history = PostgresChatMessageHistory(
            CHAT_HISTORY_TABLE, str(conversation_id), sync_connection=app_connection
        )

        return history.get_messages()
