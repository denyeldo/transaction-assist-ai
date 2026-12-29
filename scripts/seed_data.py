from decimal import Decimal

from app.database.session import SessionLocal
from app.models import AccountEntity, TransactionEntity


def seed_data() -> None:
    with SessionLocal.begin() as session:
        accounts = [
            AccountEntity(
                account_id="ACC001",
                customer_id="CUST001",
                currency="SGD",
                status="ACTIVE",
                ledger_balance=Decimal("5500.00"),
                earmarked_balance=Decimal("2000.00"),
            ),
            AccountEntity(
                account_id="ACC004",
                customer_id="CUST002",
                currency="USD",
                status="ACTIVE",
                ledger_balance=Decimal("20000.00"),
                earmarked_balance=Decimal("1000.00"),
            ),
            AccountEntity(
                account_id="ACC007",
                customer_id="CUST003",
                currency="SGD",
                status="BLOCKED",
                ledger_balance=Decimal("10000.00"),
                earmarked_balance=Decimal("0.00"),
            ),
        ]

        for account in accounts:
            session.merge(account)

        session.flush()

        transactions = [
            TransactionEntity(
                transaction_id="TXN001",
                customer_id="CUST001",
                from_account="ACC001",
                to_account="ACC002",
                amount=Decimal("5000.00"),
                currency="SGD",
                status="FAILED",
                error_code="INSUFFICIENT_FUNDS",
            ),
            TransactionEntity(
                transaction_id="TXN002",
                customer_id="CUST001",
                from_account="ACC001",
                to_account="ACC003",
                amount=Decimal("10000.00"),
                currency="SGD",
                status="SUCCESS",
            ),
            TransactionEntity(
                transaction_id="TXN003",
                customer_id="CUST002",
                from_account="ACC004",
                to_account="ACC005",
                amount=Decimal("7500.00"),
                currency="USD",
                status="FAILED",
                error_code="FX_BOOKING_TIMEOUT",
            ),
            TransactionEntity(
                transaction_id="TXN004",
                customer_id="CUST001",
                from_account="ACC001",
                to_account="ACC006",
                amount=Decimal("3000.00"),
                currency="SGD",
                status="PENDING",
            ),
        ]

        for transaction in transactions:
            session.merge(transaction)

    print("Database seed completed successfully")


if __name__ == "__main__":
    seed_data()
