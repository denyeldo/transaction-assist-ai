import json
import logging

from decimal import Decimal, InvalidOperation

from app.services.account_service import AccountService
from app.services.transaction_service import TransactionService
from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)


class ToolExecutor:

    def __init__(
        self,
        transaction_service: TransactionService,
        account_service: AccountService,
        rag_service: RAGService,
    ):
        self.transaction_service = transaction_service
        self.account_service = account_service
        self.rag_service = rag_service

    def execute(
        self,
        tool_name: str,
        arguments: str,
    ) -> str:

        try:

            params = json.loads(arguments)

            if not isinstance(params, dict):
                raise ValueError("Tool arguments must be a JSON object")

            logger.info(
                "Executing tool: %s",
                tool_name,
            )

            match tool_name:

                case "get_transaction":

                    transaction_id = self.require_string(
                        params,
                        "transaction_id",
                    )

                    transaction = self.transaction_service.get_transaction(
                        transaction_id
                    )

                    if transaction is None:
                        return self.error("Transaction not found")

                    return transaction.model_dump_json()

                case "get_account_balance":

                    account_id = self.require_string(
                        params,
                        "account_id",
                    )

                    balance = self.account_service.get_balance(account_id)

                    if balance is None:
                        return self.error("Account not found")

                    return balance.model_dump_json()

                case "check_sufficient_funds":

                    account_id = self.require_string(
                        params,
                        "account_id",
                    )

                    amount_text = self.require_string(
                        params,
                        "amount",
                    )

                    currency = self.require_string(
                        params,
                        "currency",
                    )

                    amount = Decimal(amount_text)

                    if not amount.is_finite() or amount <= 0:
                        raise ValueError("Amount must be finite and positive")

                    result = self.account_service.check_sufficient_funds(
                        account_id=account_id,
                        amount=amount,
                        currency=currency,
                    )

                    return json.dumps(
                        result,
                        default=str,
                    )

                case "search_knowledge":

                    query = self.require_string(
                        params,
                        "query",
                    )

                    if len(query) > 4000:
                        raise ValueError("Knowledge query is too long")

                    result = self.rag_service.retrieve(query=query)

                    return json.dumps(
                        result,
                        ensure_ascii=False,
                    )

                case _:

                    return self.error("Unsupported tool")

        except (
            ValueError,
            KeyError,
            TypeError,
            InvalidOperation,
        ):

            logger.warning(
                "Tool validation failed: %s",
                tool_name,
            )

            return self.error("Invalid tool arguments or business validation failed")

        except Exception:

            logger.exception(
                "Tool execution failed: %s",
                tool_name,
            )

            return self.error("Tool execution temporarily unavailable")

    @staticmethod
    def require_string(
        params: dict,
        key: str,
    ) -> str:

        value = params.get(key)

        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string")

        value = value.strip()

        if not value:
            raise ValueError(f"{key} cannot be empty")

        return value

    @staticmethod
    def error(message: str) -> str:

        return json.dumps(
            {
                "status": "ERROR",
                "error": message,
            }
        )
