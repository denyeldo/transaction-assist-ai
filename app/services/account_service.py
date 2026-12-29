from decimal import Decimal

from app.repositories.account_repository import (
    AccountRepository,
)
from app.schemas.account import (
    Account,
    AccountBalance,
    AccountStatus,
)


class AccountService:

    def __init__(
        self,
        repository: AccountRepository,
    ):
        self.repository = repository

    def get_accounts(self) -> list[Account]:

        entities = self.repository.find_all()

        return [Account.model_validate(entity) for entity in entities]

    def get_account(
        self,
        account_id: str,
    ) -> Account | None:

        entity = self.repository.find_by_id(account_id)

        if entity is None:
            return None

        return Account.model_validate(entity)

    def get_balance(
        self,
        account_id: str,
    ) -> AccountBalance | None:

        account = self.get_account(account_id)

        if account is None:
            return None

        return AccountBalance.model_validate(account)

    def get_customer_accounts(
        self,
        customer_id: str,
    ) -> list[Account]:

        entities = self.repository.find_by_customer_id(customer_id)

        return [Account.model_validate(entity) for entity in entities]

    def check_sufficient_funds(
        self,
        account_id: str,
        amount: Decimal,
        currency: str,
    ) -> dict:

        account = self.get_account(account_id)

        if account is None:
            raise ValueError("Account not found")

        if account.status != AccountStatus.ACTIVE:
            raise ValueError("Account is not active")

        if not amount.is_finite() or amount <= 0:
            raise ValueError("Amount must be positive and finite")

        if account.currency != currency:
            raise ValueError("Currency mismatch")

        available_balance = account.available_balance

        sufficient_funds = available_balance >= amount

        shortfall = max(
            Decimal("0.00"),
            amount - available_balance,
        )

        return {
            "account_id": account_id,
            "currency": currency,
            "available_balance": available_balance,
            "required_amount": amount,
            "sufficient_funds": sufficient_funds,
            "shortfall": shortfall,
        }
