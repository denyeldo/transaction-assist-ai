BANKING_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_transaction",
            "description": (
                "Retrieve verified transaction details, "
                "including payment status, amount, currency, "
                "source account and failure error code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "transaction_id": {
                        "type": "string",
                        "description": (
                            "Transaction identifier, " "for example TXN001"
                        ),
                    }
                },
                "required": ["transaction_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account_balance",
            "description": (
                "Retrieve the current ledger balance, "
                "earmarked balance and available balance "
                "for an account."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {
                        "type": "string",
                        "description": ("Account identifier, " "for example ACC001"),
                    }
                },
                "required": ["account_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_sufficient_funds",
            "description": (
                "Check whether an account currently has "
                "sufficient available funds for a payment. "
                "Calculate the current funding shortfall."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {
                        "type": "string",
                    },
                    "amount": {
                        "type": "string",
                        "description": (
                            "Payment amount represented " "as a decimal string"
                        ),
                    },
                    "currency": {
                        "type": "string",
                        "description": (
                            "Three-letter currency code, " "for example SGD"
                        ),
                    },
                },
                "required": [
                    "account_id",
                    "amount",
                    "currency",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Search banking SOP documents for operational "
                "procedures, failure resolution, payment "
                "reversal and FX booking guidance. "
                "When investigating a failed transaction, "
                "include its verified error code in the query."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Search question or error code, "
                            "for example INSUFFICIENT_FUNDS "
                            "payment resolution procedure"
                        ),
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]
