from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["auto", "original", "cleaned"]


class SqlRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sql: str = Field(min_length=1, max_length=8000)
    source: Source = "auto"


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=2, max_length=1000)
    source: Source = "auto"
    explain: bool = True


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=2, max_length=1000)
    conversation_id: str | None = None
    source: Source = "auto"


class Answer(BaseModel):
    mode: Literal["ai", "rule", "manual"]
    question: str | None = None
    sql: str | None = None  # the validated query as shown to users (table is "data")
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    explanation: str | None = None
    chart: dict | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    attempts: list[dict] = Field(default_factory=list)
    provider: str | None = None
    duration_ms: int = 0
    source: str = "original"
    history_id: str | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    answer: Answer
