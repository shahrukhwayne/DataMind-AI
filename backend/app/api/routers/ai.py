"""Text-to-SQL, SQL console, AI status and chat endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response

from app.api.deps import CurrentUser, get_current_user, heavy_rate_limit
from app.llm.prompts import schema_block
from app.schemas.ai import Answer, AskRequest, ChatRequest, ChatResponse, SqlRunRequest
from app.services.analyst import Analyst
from app.services.chat import ChatService
from app.services.datastore import DataStore

router = APIRouter(prefix="/api/v1", tags=["ai"])
User = Annotated[CurrentUser, Depends(get_current_user)]
Heavy = Annotated[CurrentUser, Depends(heavy_rate_limit)]


def _parts(request: Request) -> tuple[DataStore, Analyst]:
    s, db = request.app.state.settings, request.app.state.db
    return DataStore(s, db), Analyst(s, db, request.app.state.llm)


@router.get("/ai/status", summary="Which AI mode is active (never exposes keys)")
def ai_status(request: Request, _: User) -> dict:
    llm, s = request.app.state.llm, request.app.state.settings
    return {
        "mode": "ai" if llm else "basic",
        "provider": llm.provider if llm else None,
        "model": llm.model if llm else None,
        "sends_sample_values": bool(llm) and s.llm_send_sample_values,
        "sql_max_rows": s.sql_max_rows,
        "sql_timeout_seconds": s.sql_timeout_seconds,
    }


@router.get("/datasets/{dataset_id}/sql/schema", summary="The schema as the SQL engine/AI sees it")
def sql_schema(
    dataset_id: str,
    request: Request,
    user: User,
    source: str = Query(default="auto", pattern="^(auto|original|cleaned)$"),
) -> dict:
    store, _ = _parts(request)
    ctx = store.context(dataset_id, user.id, source)
    return {
        "table": "data",
        "source": ctx.source,
        "rows": ctx.row_count,
        "description": schema_block(ctx, False),
        "columns": [{"name": c.name, "original_name": c.original_name, "type": c.detected_type} for c in ctx.columns],
    }


@router.post("/datasets/{dataset_id}/sql/run", response_model=Answer, summary="Run your own read-only SQL")
def run_sql(dataset_id: str, body: SqlRunRequest, request: Request, user: Heavy) -> Answer:
    store, analyst = _parts(request)
    return analyst.run_manual(store.context(dataset_id, user.id, body.source), user.id, body.sql)


@router.post(
    "/datasets/{dataset_id}/sql/ask",
    response_model=Answer,
    summary="Ask a question; the SQL is generated, validated and run",
)
def ask(dataset_id: str, body: AskRequest, request: Request, user: Heavy) -> Answer:
    store, analyst = _parts(request)
    return analyst.ask(store.context(dataset_id, user.id, body.source), user.id, body.question, explain=body.explain)


@router.get("/datasets/{dataset_id}/sql/history", summary="Query history (successes, rejections and errors)")
def sql_history(
    dataset_id: str, request: Request, user: User, limit: int = Query(default=50, ge=1, le=200)
) -> list[dict]:
    store, analyst = _parts(request)
    store.context(dataset_id, user.id, "original")  # ownership check
    return analyst.history(dataset_id, user.id, limit)


def _chat(request: Request) -> ChatService:
    store, analyst = _parts(request)
    return ChatService(request.app.state.db, analyst, store)


@router.post("/datasets/{dataset_id}/chat", response_model=ChatResponse, summary="Send a chat message about a dataset")
def chat(dataset_id: str, body: ChatRequest, request: Request, user: Heavy) -> ChatResponse:
    cid, answer = _chat(request).send(dataset_id, user.id, body.message, body.conversation_id, body.source)
    return ChatResponse(conversation_id=cid, answer=answer)


@router.get("/datasets/{dataset_id}/conversations", summary="Conversations for a dataset")
def conversations(dataset_id: str, request: Request, user: User) -> list[dict]:
    store, _ = _parts(request)
    store.context(dataset_id, user.id, "original")
    return _chat(request).list(dataset_id, user.id)


@router.get("/conversations/{conversation_id}", summary="One conversation with all messages")
def get_conversation(conversation_id: str, request: Request, user: User) -> dict:
    return _chat(request).get(conversation_id, user.id)


@router.delete("/conversations/{conversation_id}", status_code=204, summary="Delete a conversation")
def delete_conversation(conversation_id: str, request: Request, user: User) -> Response:
    _chat(request).delete(conversation_id, user.id)
    return Response(status_code=204)
