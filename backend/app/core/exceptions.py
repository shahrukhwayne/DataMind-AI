"""Application exceptions.

Every error the API deliberately raises derives from ``AppError``. A single
handler in ``main.py`` turns them into a consistent JSON envelope:

    {"error": {"code": "file_too_large", "message": "..."}}
"""


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidFileError(AppError):
    """The upload is not a valid file of the type it claims to be."""

    status_code = 400
    code = "invalid_file"


class FileTooLargeError(AppError):
    status_code = 413
    code = "file_too_large"


class UnsupportedFileTypeError(AppError):
    status_code = 415
    code = "unsupported_file_type"


class DatasetParseError(AppError):
    """The file is the right type but its contents cannot be turned into a table."""

    status_code = 422
    code = "dataset_parse_error"


class EmptyDatasetError(DatasetParseError):
    code = "empty_dataset"


class DatasetTooLargeError(DatasetParseError):
    code = "dataset_too_large"


class DatasetNotFoundError(AppError):
    status_code = 404
    code = "dataset_not_found"


class BadRequestError(AppError):
    status_code = 400
    code = "bad_request"


class AuthenticationError(AppError):
    status_code = 401
    code = "unauthorized"


class ForbiddenError(AppError):
    status_code = 403
    code = "forbidden"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class RateLimitError(AppError):
    status_code = 429
    code = "rate_limited"


class SqlRejectedError(AppError):
    """Generated or user-supplied SQL failed safety validation."""

    status_code = 400
    code = "sql_rejected"


class QueryExecutionError(AppError):
    status_code = 400
    code = "query_failed"


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class LLMUnavailableError(AppError):
    status_code = 503
    code = "llm_unavailable"
