import re

from pathlib import Path

base = Path("knowledge_base")


files = [
    (
        "payment-sop.txt",
        "payment-sop-v3.txt",
        3,
    ),
    (
        "fx-sop.txt",
        "fx-sop-v2.txt",
        2,
    ),
    (
        "transaction-reversal-sop.txt",
        "transaction-reversal-sop-v2.txt",
        2,
    ),
]


for original, target, version in files:

    source = (base / original).read_text(encoding="utf-8")

    updated, n = re.subn(
        r"(?im)^[ \t]*Version[ \t]*:[^\r\n]+",
        f"Version: {version}",
        source,
    )

    if not n:

        raise ValueError(f"Missing version header: {original}")

    if original == "payment-sop.txt":

        updated = re.sub(
            r"(?im)^Escalation:[ \t]*$",
            "General Guidance:\nEscalation:",
            updated,
        )

    destination = base / target

    if destination.exists() and destination.read_text(encoding="utf-8") != updated:

        raise FileExistsError(destination)

    destination.write_text(
        updated,
        encoding="utf-8",
    )

    print(destination)
