from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException

from app.repositories.account_repository import (
    AccountRepository,
)
from app.schemas.account import Account, AccountBalance
from app.services.account_service import AccountService

router = APIRouter(
    prefix="/api/v1/accounts",
    tags=["Accounts"],
)

account_repository = AccountRepository()

account_service = AccountService(
    repository=account_repository,
)


def get_account_service() -> AccountService:
    return account_service


@router.get("", response_model=list[Account])
def get_accounts(
    service: AccountService = Depends(get_account_service),
):
    return service.get_accounts()


@router.get(
    "/{account_id}",
    response_model=Account,
)
def get_account(
    account_id: str,
    service: AccountService = Depends(get_account_service),
):
    account = service.get_account(account_id)

    if account is None:
        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    return account


@router.get(
    "/{account_id}/balance",
    response_model=AccountBalance,
)
def get_balance(
    account_id: str,
    service: AccountService = Depends(get_account_service),
):
    balance = service.get_balance(account_id)

    if balance is None:
        raise HTTPException(
            status_code=404,
            detail="Account not found",
        )

    return balance


@router.get("/{account_id}/check-funds")
def check_sufficient_funds(
    account_id: str,
    amount: Decimal,
    currency: str,
    service: AccountService = Depends(get_account_service),
):
    try:
        return service.check_sufficient_funds(
            account_id=account_id,
            amount=amount,
            currency=currency,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
