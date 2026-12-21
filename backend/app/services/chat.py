"""Persisted conversations about a dataset, with follow-up context for the model."""

import logging

import sqlalchemy as sa

from app.core.exceptions import DatasetNotFoundError
from app.db.models import Conversation, Message
from app.db.session import Database
from app.llm.base import ChatMessage
from app.schemas.ai import Answer
from app.services.analyst import Analyst
from app.services.datastore import DataStore, json_safe

logger = logging.getLogger(__name__)
HISTORY_MESSAGES = 6  # last three exchanges
STORED_ROWS = 50


class ChatService:
    def __init__(self, db: Database, analyst: Analyst, store: DataStore) -> None:
        self.db, self.analyst, self.store = db, analyst, store

    def _history(self, conv: Conversation) -> list[ChatMessage]:
        out: list[ChatMessage] = []
        for m in conv.messages[-HISTORY_MESSAGES:]:
            if m.role == "user":
                out.append(ChatMessage("user", m.content))
            else:
                # Preserve the prior natural-language finding as well as its validated SQL.
                # This lets follow-ups refer to conclusions ("the best region") and query details.
                payload = m.payload or {}
                sql = payload.get("sql")
                text = m.content or "(no previous answer)"
                if sql:
                    text += f"\n\nPrevious validated query:\n```sql\n{sql}\n```"
                rows = payload.get("row_count")
                if sql and rows is not None:
                    text += f"\n(returned {rows} rows)"
                out.append(ChatMessage("assistant", text))
        while out and out[0].role != "user":
            out.pop(0)
        merged: list[ChatMessage] = []
        for m in out:  # providers require strictly alternating roles
            if merged and merged[-1].role == m.role:
                merged[-1] = ChatMessage(m.role, merged[-1].content + "\n" + m.content)
            else:
                merged.append(m)
        return merged

    def send(
        self, dataset_id: str, owner_id: str, message: str, conversation_id: str | None, source: str
    ) -> tuple[str, Answer]:
        ctx = self.store.context(dataset_id, owner_id, source)
        with self.db.session() as session:
            if conversation_id:
                conv = session.get(Conversation, conversation_id)
                if conv is None or conv.owner_id != owner_id or conv.dataset_id != dataset_id:
                    raise DatasetNotFoundError("Conversation not found.")
            else:
                conv = Conversation(dataset_id=dataset_id, owner_id=owner_id, title=message.strip()[:80])
                session.add(conv)
                session.flush()
            history = self._history(conv)
            n = len(conv.messages)
            conv_id = conv.id
            session.add(Message(conversation_id=conv_id, seq=n, role="user", content=message))
            session.commit()

        answer = self.analyst.ask(ctx, owner_id, message, history)

        stored = answer.model_dump()
        stored["rows"] = stored["rows"][:STORED_ROWS]
        content = answer.explanation or answer.error or ""
        with self.db.session() as session:
            session.add(
                Message(
                    conversation_id=conv_id,
                    seq=n + 1,
                    role="assistant",
                    content=content,
                    payload=json_safe_dict(stored),
                )
            )
            session.commit()
        return conv_id, answer

    def list(self, dataset_id: str, owner_id: str) -> list[dict]:
        with self.db.session() as session:
            rows = session.scalars(
                sa.select(Conversation)
                .where(Conversation.dataset_id == dataset_id, Conversation.owner_id == owner_id)
                .order_by(Conversation.created_at.desc())
            ).all()
            return [{"id": c.id, "title": c.title, "created_at": json_safe(c.created_at)} for c in rows]

    def get(self, conversation_id: str, owner_id: str) -> dict:
        with self.db.session() as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None or conv.owner_id != owner_id:
                raise DatasetNotFoundError("Conversation not found.")
            return {
                "id": conv.id,
                "dataset_id": conv.dataset_id,
                "title": conv.title,
                "messages": [
                    {
                        "id": m.id,
                        "role": m.role,
                        "content": m.content,
                        "payload": m.payload,
                        "created_at": json_safe(m.created_at),
                    }
                    for m in conv.messages
                ],
            }

    def delete(self, conversation_id: str, owner_id: str) -> None:
        with self.db.session() as session:
            conv = session.get(Conversation, conversation_id)
            if conv is None or conv.owner_id != owner_id:
                raise DatasetNotFoundError("Conversation not found.")
            session.delete(conv)
            session.commit()


def json_safe_dict(d: dict) -> dict:
    """Round-trip through JSON-safe conversion (rows may contain datetimes/decimals)."""
    if isinstance(d, dict):
        return {k: json_safe_dict(v) for k, v in d.items()}
    if isinstance(d, list | tuple):
        return [json_safe_dict(v) for v in d]
    return json_safe(d) if not isinstance(d, str | int | float | bool | type(None)) else d
