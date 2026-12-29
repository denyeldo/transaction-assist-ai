from fastapi import APIRouter, Depends, HTTPException

from app.repositories.transaction_repository import (
    TransactionRepository,
)
from app.schemas.transaction import (
    Transaction,
    TransactionStatus,
)
from app.services.transaction_service import (
    TransactionService,
)

router = APIRouter(
    prefix="/api/v1/transactions",
    tags=["Transactions"],
)

transaction_repository = TransactionRepository()

transaction_service = TransactionService(
    repository=transaction_repository,
)


def get_transaction_service() -> TransactionService:
    return transaction_service


@router.get("", response_model=list[Transaction])
def get_transactions(
    status: TransactionStatus | None = None,
    service: TransactionService = Depends(get_transaction_service),
):
    return service.get_transactions(status)


@router.get(
    "/{transaction_id}",
    response_model=Transaction,
)
def get_transaction(
    transaction_id: str,
    service: TransactionService = Depends(get_transaction_service),
):
    transaction = service.get_transaction(transaction_id)

    if transaction is None:
        raise HTTPException(
            status_code=404,
            detail="Transaction not found",
        )

    return transaction
