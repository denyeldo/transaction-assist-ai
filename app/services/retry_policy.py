from app.schemas.chat import RetryDecision


def decide_retry(
    status: str,
    error_code: str | None,
) -> RetryDecision:

    if status == "FAILED" and error_code == "FX_BOOKING_TIMEOUT":

        return RetryDecision(
            reason_code="FX_STATUS_UNVERIFIED",
            reason=(
                "Retry is not authorized. "
                "A timeout is not proof that FX failed. "
                "Even a successful FX booking does not "
                "authorize retry of the payment."
            ),
            required_checks=[
                "Verify original payment state.",
                "Retrieve the FX booking reference " "and verify actual booking state.",
                "Check quote validity and " "reconcile both states.",
                "Escalate unknown or inconsistent " "states to FX/payment operations.",
            ],
        )

    if status == "FAILED" and error_code == "INSUFFICIENT_FUNDS":

        return RetryDecision(
            reason_code="PAYMENT_AND_FUNDS_NOT_VERIFIED",
            reason=(
                "Funding availability alone does not " "authorize another payment."
            ),
            required_checks=[
                "Verify original payment " "was not completed.",
                "Verify available funds, account " "eligibility and applicable fees.",
                "Obtain authorization through the " "controlled payment workflow.",
            ],
        )

    return RetryDecision(
        reason_code="RETRY_NOT_AUTHORIZED",
        reason=("The support chatbot cannot " "authorize or execute a retry."),
        required_checks=[
            "Verify the original payment and " "any downstream side effects.",
            "Follow the bank's approved recovery " "and authorization workflow.",
        ],
    )
