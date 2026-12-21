"""HTTP client for the DataMind AI backend.

The UI never imports backend code; it only speaks to the REST API. Every failure becomes an ``ApiError``
whose message is safe to show to a user. The bearer token is held per ``ApiClient`` instance (one per
Streamlit session), never in module globals, so users cannot see each other's data.
"""

import os
import re
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://localhost:8000"
MIME_TYPES = {"csv": "text/csv", "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


class ApiError(Exception):
    def __init__(self, message: str, status_code: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code

    @property
    def is_auth_error(self) -> bool:
        return self.status_code == 401


class ApiClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
        token: str | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("API_BASE_URL")
            or "https://data-mind-ai-nine.vercel.app"
        ).rstrip("/")
        self._timeout, self._transport, self.token = timeout, transport, token

    # ------------------------------------------------------------------ core
    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            with httpx.Client(
                base_url=self.base_url, timeout=self._timeout, transport=self._transport, headers=headers
            ) as client:
                response = client.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise ApiError(f"Cannot reach the backend at {self.base_url}. Is it running?") from exc
        except httpx.TimeoutException as exc:
            raise ApiError("The backend took too long to respond. Try a smaller dataset or simpler request.") from exc
        except httpx.HTTPError as exc:
            raise ApiError(f"Network error while contacting the backend: {exc}") from exc
        if not response.is_success:
            raise self._to_error(response)
        return response

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._send(method, path, **kwargs)
        return None if response.status_code == 204 else response.json()

    @staticmethod
    def _to_error(response: httpx.Response) -> ApiError:
        try:
            body = response.json()
        except ValueError:
            return ApiError(
                f"Unexpected response from the backend (HTTP {response.status_code}).", response.status_code
            )
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            err = body["error"]
            return ApiError(err.get("message", "Request failed."), response.status_code, err.get("code"))
        if isinstance(body, dict) and "detail" in body:  # FastAPI request-validation errors
            return ApiError(
                "The request was invalid. Please check the inputs and try again.",
                response.status_code,
                "invalid_request",
            )
        return ApiError(f"Request failed (HTTP {response.status_code}).", response.status_code)

    def get(self, path: str, **params: Any) -> Any:
        return self._request("GET", path, params={k: v for k, v in params.items() if v is not None})

    def post(self, path: str, json: Any = None, **params: Any) -> Any:
        return self._request(
            "POST",
            path,
            json=json if json is not None else {},
            params={k: v for k, v in params.items() if v is not None},
        )

    def delete(self, path: str) -> None:
        self._request("DELETE", path)

    def download(self, path: str, method: str = "GET", json: Any = None, **params: Any) -> tuple[bytes, str]:
        """Fetch a file. Returns (bytes, suggested filename)."""
        kwargs: dict[str, Any] = {"params": {k: v for k, v in params.items() if v is not None}}
        if json is not None:
            kwargs["json"] = json
        response = self._send(method, path, **kwargs)
        match = re.search(r'filename="([^"]+)"', response.headers.get("content-disposition", ""))
        return response.content, match.group(1) if match else "download"

    # ------------------------------------------------------------------ auth
    def register(self, email: str, password: str) -> dict:
        return self.post("/api/v1/auth/register", {"email": email, "password": password})

    def login(self, email: str, password: str) -> dict:
        return self.post("/api/v1/auth/login", {"email": email, "password": password})

    def me(self) -> dict:
        return self.get("/api/v1/auth/me")

    # -------------------------------------------------------------- datasets
    def health(self) -> dict:
        return self.get("/health")

    def upload(self, filename: str, content: bytes) -> dict:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        return self._request(
            "POST",
            "/api/v1/datasets",
            files={"file": (filename, content, MIME_TYPES.get(ext, "application/octet-stream"))},
        )

    def list_datasets(self) -> list[dict]:
        return self.get("/api/v1/datasets")

    def get_dataset(self, dataset_id: str) -> dict:
        return self.get(f"/api/v1/datasets/{dataset_id}")

    def preview(self, dataset_id: str, limit: int = 20, offset: int = 0, source: str = "auto") -> dict:
        return self.get(f"/api/v1/datasets/{dataset_id}/preview", limit=limit, offset=offset, source=source)

    def delete_dataset(self, dataset_id: str) -> None:
        self.delete(f"/api/v1/datasets/{dataset_id}")

    # --------------------------------------------- per-dataset analysis helpers
    def ds(self, dataset_id: str, tail: str) -> str:
        return f"/api/v1/datasets/{dataset_id}/{tail.lstrip('/')}"
