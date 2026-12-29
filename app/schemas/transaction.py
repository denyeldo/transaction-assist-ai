from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict


class TransactionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    PENDING = "PENDING"
    REVERSED = "REVERSED"


class Transaction(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    transaction_id: str
    customer_id: str
    from_account: str
    to_account: str
    amount: Decimal
    currency: str
    status: TransactionStatus
    error_code: str | None = None
