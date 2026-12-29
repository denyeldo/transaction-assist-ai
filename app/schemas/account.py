from decimal import Decimal
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
)


class AccountStatus(str, Enum):
    ACTIVE = "ACTIVE"
    BLOCKED = "BLOCKED"
    CLOSED = "CLOSED"


class Account(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    account_id: str
    customer_id: str
    currency: str
    status: AccountStatus
    ledger_balance: Decimal
    earmarked_balance: Decimal = Field(ge=0)

    @computed_field
    @property
    def available_balance(self) -> Decimal:
        return self.ledger_balance - self.earmarked_balance


class AccountBalance(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    account_id: str
    currency: str
    ledger_balance: Decimal
    earmarked_balance: Decimal
    available_balance: Decimal
