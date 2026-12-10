"""Domain exception hierarchy cleanly mapped to HTTP responses."""


class AppException(Exception):
    """Base application error carrying safe public error metadata."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        detail: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.detail = detail
        super().__init__(message)


class AuthenticationError(AppException):
    """Raised when credentials are missing or invalid."""

    def __init__(self, message: str = "Authentication required.") -> None:
        super().__init__(status_code=401, code="UNAUTHORIZED", message=message)


class ForbiddenError(AppException):
    """Raised when an authenticated user lacks access or role privileges."""

    def __init__(self, message: str = "Access denied.") -> None:
        super().__init__(status_code=403, code="FORBIDDEN", message=message)


class NotFoundError(AppException):
    """Raised when a requested resource does not exist for the current user."""

    def __init__(self, message: str = "Requested resource was not found.") -> None:
        super().__init__(status_code=404, code="NOT_FOUND", message=message)


class ConflictError(AppException):
    """Raised when an operation conflicts with the resource's current state."""

    def __init__(self, message: str = "Operation conflicts with current state.") -> None:
        super().__init__(status_code=409, code="CONFLICT", message=message)


class ValidationError(AppException):
    """Raised for invalid request semantics outside structural Pydantic checks."""

    def __init__(self, message: str, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(status_code=400, code=code, message=message)


class UnsupportedFileTypeError(AppException):
    """Raised when an uploaded file extension or magic signature is unsupported."""

    def __init__(
        self,
        message: str = "Only valid .pdf, .docx, and .txt files are supported.",
    ) -> None:
        super().__init__(status_code=415, code="UNSUPPORTED_FILE_TYPE", message=message)


class FileTooLargeError(AppException):
    """Raised when an uploaded file exceeds configured byte limits."""

    def __init__(self, max_bytes: int) -> None:
        max_mb = max_bytes / (1024 * 1024)
        super().__init__(
            status_code=413,
            code="FILE_TOO_LARGE",
            message=f"Uploaded file exceeds maximum allowed size of {max_mb:.1f} MB.",
        )


class DocumentExtractionError(AppException):
    """Raised when a document cannot be parsed or contains no extractable text."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(status_code=422, code=code, message=message)


class UpstreamProviderError(AppException):
    """Raised when an external service (LLM, Qdrant, Embedding) fails."""

    def __init__(
        self,
        message: str = "An upstream AI or storage dependency failed.",
        code: str = "UPSTREAM_PROVIDER_ERROR",
    ) -> None:
        super().__init__(status_code=502, code=code, message=message)


class UpstreamTimeoutError(AppException):
    """Raised when an external service times out."""

    def __init__(
        self,
        message: str = "Upstream AI or database dependency timed out.",
    ) -> None:
        super().__init__(status_code=504, code="UPSTREAM_TIMEOUT", message=message)


class ConfigurationError(AppException):
    """Raised when required runtime configuration or secrets are missing."""

    def __init__(self, message: str) -> None:
        super().__init__(status_code=500, code="CONFIGURATION_ERROR", message=message)
