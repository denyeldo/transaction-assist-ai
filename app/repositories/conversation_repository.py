from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from app.database.session import SessionLocal
from app.models.conversation import ConversationEntity
from app.models.conversation_message import (
    ConversationMessageEntity,
)
from app.schemas.chat import ChatMessage


class ConversationRepository:

    def get_recent_messages(
        self,
        conversation_id: str,
        limit: int = 10,
    ) -> list[ChatMessage]:

        with SessionLocal() as session:

            statement = (
                select(ConversationMessageEntity)
                .where(ConversationMessageEntity.conversation_id == conversation_id)
                .order_by(ConversationMessageEntity.message_id.desc())
                .limit(limit)
            )

            entities = list(session.scalars(statement).all())

            entities.reverse()

            return [
                ChatMessage(
                    role=entity.role,
                    content=entity.content,
                )
                for entity in entities
            ]

    def save_messages(
        self,
        conversation_id: str,
        messages: list[ChatMessage],
    ) -> None:

        with SessionLocal.begin() as session:

            statement = (
                insert(ConversationEntity)
                .values(conversation_id=conversation_id)
                .on_conflict_do_nothing(index_elements=["conversation_id"])
            )

            session.execute(statement)

            for message in messages:

                entity = ConversationMessageEntity(
                    conversation_id=conversation_id,
                    role=message.role,
                    content=message.content,
                )

                session.add(entity)

            session.execute(
                update(ConversationEntity)
                .where(ConversationEntity.conversation_id == conversation_id)
                .values(updated_at=func.now())
            )

    def delete_conversation(
        self,
        conversation_id: str,
    ) -> None:

        with SessionLocal.begin() as session:

            conversation = session.get(
                ConversationEntity,
                conversation_id,
            )

            if conversation is not None:
                session.delete(conversation)
