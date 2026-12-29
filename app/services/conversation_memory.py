from app.repositories.conversation_repository import (
    ConversationRepository,
)
from app.schemas.chat import ChatMessage


class ConversationMemory:

    def __init__(
        self,
        repository: ConversationRepository,
        max_messages: int = 10,
    ):
        self.repository = repository
        self.max_messages = max_messages

    def get_messages(
        self,
        conversation_id: str,
    ) -> list[ChatMessage]:

        return self.repository.get_recent_messages(
            conversation_id=conversation_id,
            limit=self.max_messages,
        )

    def add_messages(
        self,
        conversation_id: str,
        messages: list[ChatMessage],
    ) -> None:

        self.repository.save_messages(
            conversation_id=conversation_id,
            messages=messages,
        )

    def clear(
        self,
        conversation_id: str,
    ) -> None:

        self.repository.delete_conversation(conversation_id)
