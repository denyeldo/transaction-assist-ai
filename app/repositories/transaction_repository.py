from sqlalchemy import select

from app.database.session import SessionLocal
from app.models.transaction import TransactionEntity


class TransactionRepository:

    def find_by_id(
        self,
        transaction_id: str,
    ) -> TransactionEntity | None:

        with SessionLocal() as session:
            return session.get(
                TransactionEntity,
                transaction_id,
            )

    def find_all(self) -> list[TransactionEntity]:

        with SessionLocal() as session:
            statement = select(TransactionEntity).order_by(
                TransactionEntity.transaction_id
            )

            return list(session.scalars(statement).all())

    def find_by_status(
        self,
        status: str,
    ) -> list[TransactionEntity]:

        with SessionLocal() as session:
            statement = (
                select(TransactionEntity)
                .where(TransactionEntity.status == status)
                .order_by(TransactionEntity.transaction_id)
            )

            return list(session.scalars(statement).all())

    def find_by_customer_id(
        self,
        customer_id: str,
    ) -> list[TransactionEntity]:

        with SessionLocal() as session:
            statement = (
                select(TransactionEntity)
                .where(TransactionEntity.customer_id == customer_id)
                .order_by(TransactionEntity.transaction_id)
            )

            return list(session.scalars(statement).all())
