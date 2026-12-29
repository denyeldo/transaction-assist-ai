from sqlalchemy import select

from app.database.session import SessionLocal
from app.models.account import AccountEntity


class AccountRepository:

    def find_by_id(
        self,
        account_id: str,
    ) -> AccountEntity | None:

        with SessionLocal() as session:
            return session.get(
                AccountEntity,
                account_id,
            )

    def find_all(self) -> list[AccountEntity]:

        with SessionLocal() as session:
            statement = select(AccountEntity).order_by(AccountEntity.account_id)

            return list(session.scalars(statement).all())

    def find_by_customer_id(
        self,
        customer_id: str,
    ) -> list[AccountEntity]:

        with SessionLocal() as session:
            statement = (
                select(AccountEntity)
                .where(AccountEntity.customer_id == customer_id)
                .order_by(AccountEntity.account_id)
            )

            return list(session.scalars(statement).all())
