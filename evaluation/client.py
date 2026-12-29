import json
import time

from urllib.error import (
    HTTPError,
    URLError,
)

from urllib.request import (
    Request,
    urlopen,
)


class EvaluationClient:

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 120.0,
    ):

        self.base_url = base_url.rstrip("/")

        self.timeout = timeout

    def post(
        self,
        path: str,
        body: dict,
    ) -> tuple[dict, float]:

        request = Request(
            url=self.base_url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        start = time.perf_counter()

        try:

            with urlopen(
                request,
                timeout=self.timeout,
            ) as response:

                data = json.load(response)

        except HTTPError as exc:

            detail = exc.read().decode(
                "utf-8",
                errors="replace",
            )

            raise RuntimeError(f"{path}: HTTP {exc.code}: {detail[:500]}") from exc

        except (
            URLError,
            TimeoutError,
            ValueError,
        ) as exc:

            raise RuntimeError(f"{path}: {exc}") from exc

        latency_ms = (time.perf_counter() - start) * 1000

        if not isinstance(data, dict):

            raise ValueError("Expected a JSON object")

        return data, latency_ms
