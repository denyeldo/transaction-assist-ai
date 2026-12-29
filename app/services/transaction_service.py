from app.repositories.transaction_repository import (
    TransactionRepository,
)
from app.schemas.transaction import (
    Transaction,
    TransactionStatus,
)


class TransactionService:

    def __init__(
        self,
        repository: TransactionRepository,
    ):
        self.repository = repository

    def get_transaction(
        self,
        transaction_id: str,
    ) -> Transaction | None:

        entity = self.repository.find_by_id(transaction_id)

        if entity is None:
            return None

        return Transaction.model_validate(entity)

    def get_transactions(
        self,
        status: TransactionStatus | None = None,
    ) -> list[Transaction]:

        if status is None:
            entities = self.repository.find_all()
        else:
            entities = self.repository.find_by_status(status.value)

        return [Transaction.model_validate(entity) for entity in entities]

    def get_customer_transactions(
        self,
        customer_id: str,
    ) -> list[Transaction]:

        entities = self.repository.find_by_customer_id(customer_id)

        return [Transaction.model_validate(entity) for entity in entities]
