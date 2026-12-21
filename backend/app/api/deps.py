"""FastAPI dependencies: shared services, authentication, rate limiting."""

from dataclasses import dataclass

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings
from app.core.auth import decode_access_token
from app.core.exceptions import AuthenticationError, ForbiddenError
from app.core.ratelimit import RateLimiter
from app.db.models import User
from app.db.session import Database
from app.services.datasets import DatasetService

_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class CurrentUser:
    id: str
    email: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_limiter(request: Request) -> RateLimiter:
    return request.app.state.limiter


def get_current_user(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> CurrentUser:
    if creds is None or not creds.credentials:
        raise AuthenticationError("Authentication required. Please sign in.")
    user_id = decode_access_token(creds.credentials, request.app.state.secret_key)
    with request.app.state.db.session() as session:
        user = session.get(User, user_id)
        if user is None:
            raise AuthenticationError("Invalid authentication token.")
        if not user.is_active:
            raise ForbiddenError("This account has been deactivated.")
        return CurrentUser(id=user.id, email=user.email, role=user.role)


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.is_admin:
        raise ForbiddenError("Administrator access required.")
    return user


def heavy_rate_limit(request: Request, user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Throttle expensive endpoints (upload, AI, ML, reports) per user."""
    request.app.state.limiter.check(f"heavy:{user.id}", request.app.state.settings.heavy_rate_limit_per_minute)
    return user


def get_dataset_service(request: Request) -> DatasetService:
    return DatasetService(request.app.state.settings, request.app.state.db)
