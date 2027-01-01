"""Errors in the shape OpenAI clients already understand."""


class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.headers = headers or {}

    def body(self) -> dict:
        kind = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}.get(
            self.status, "invalid_request_error" if self.status < 500 else "api_error"
        )
        return {"error": {"message": self.message, "type": kind, "code": self.code, "param": None}}


class ProviderError(Exception):
    """A provider call failed. `retryable` means another provider may succeed."""

    def __init__(self, provider: str, message: str, status: int | None = None, retryable: bool = True):
        super().__init__(f"{provider}: {message}")
        self.provider, self.status, self.retryable = provider, status, retryable


def is_retryable(status: int | None) -> bool:
    # 401/403/404 are the gateway's own misconfiguration of that provider (bad key, unknown
    # model), so another provider can still answer. 400/413/422 mean the request itself is bad.
    return status is None or status in (401, 402, 403, 404, 408, 409, 429) or status >= 500
