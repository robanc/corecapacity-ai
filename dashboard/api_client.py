"""HTTP client for the CoreCapacity AI dashboard."""

import os

import httpx


API_URL = os.getenv(
    "CORECAPACITY_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


class APIClient:

    def __init__(self, base_url=API_URL):

        self.base_url = base_url.rstrip("/")

    def request(self, method, endpoint, **kwargs):

        try:

            response = httpx.request(
                method,
                f"{self.base_url}{endpoint}",
                timeout=30.0,
                **kwargs
            )

            response.raise_for_status()

            return response.json()

        except httpx.HTTPStatusError as exc:

            try:
                detail = exc.response.json().get(
                    "detail",
                    exc.response.text
                )
            except ValueError:
                detail = exc.response.text

            raise RuntimeError(
                f"API error {exc.response.status_code}: "
                f"{detail}"
            ) from exc

        except httpx.RequestError as exc:

            raise RuntimeError(
                f"Unable to connect to API at "
                f"{self.base_url}: {exc}"
            ) from exc

    def health(self):

        return self.request("GET", "/health")

    def institutions(self):

        return self.request("GET", "/institutions")

    def model(self):

        return self.request("GET", "/model")

    def forecast(self, payload):

        return self.request(
            "POST",
            "/forecast",
            json=payload
        )


    def historical_comparison(self, payload):

        return self.request(
            "POST",
            "/historical-comparison",
            json=payload
        )
