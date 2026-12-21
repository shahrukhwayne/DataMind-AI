import logging

from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, select

from app.api.deps import CurrentUser, get_current_user, require_admin
from app.core.auth import (
    MIN_PASSWORD_LENGTH,
    create_access_token,
    hash_password,
    is_valid_email,
    normalize_email,
    verify_password,
)
from app.core.exceptions import AuthenticationError, BadRequestError, ConflictError, ForbiddenError
from app.db.models import User
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserOut

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["auth"])

# Verifying against this when the email is unknown keeps login timing similar for both cases.
_DUMMY_HASH = hash_password("not-a-real-password")


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@router.post("/auth/register", response_model=UserOut, status_code=201, summary="Create an account")
def register(body: RegisterRequest, request: Request) -> User:
    settings = request.app.state.settings
    if not settings.allow_registration:
        raise ForbiddenError("Registration is disabled on this server.")
    request.app.state.limiter.check(f"register:{_client_ip(request)}", settings.login_rate_limit_per_minute)

    email = normalize_email(body.email)
    if not is_valid_email(email):
        raise BadRequestError("Please enter a valid email address.")
    if len(body.password) < MIN_PASSWORD_LENGTH:
        raise BadRequestError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")

    with request.app.state.db.session() as session:
        if session.scalar(select(User).where(User.email == email)):
            raise ConflictError("An account with this email already exists.")
        first_user = (session.scalar(select(func.count()).select_from(User)) or 0) == 0
        user = User(email=email, password_hash=hash_password(body.password), role="admin" if first_user else "user")
        session.add(user)
        session.commit()
        logger.info("Registered user id=%s role=%s", user.id, user.role)
        return user


@router.post("/auth/login", response_model=TokenResponse, summary="Sign in and receive an access token")
def login(body: LoginRequest, request: Request) -> TokenResponse:
    settings = request.app.state.settings
    email = normalize_email(body.email)
    request.app.state.limiter.check(f"login:{_client_ip(request)}:{email}", settings.login_rate_limit_per_minute)

    with request.app.state.db.session() as session:
        user = session.scalar(select(User).where(User.email == email))
        valid = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
        if not user or not valid:
            raise AuthenticationError("Incorrect email or password.")
        if not user.is_active:
            raise ForbiddenError("This account has been deactivated.")
        token, ttl = create_access_token(user.id, request.app.state.secret_key, settings.access_token_ttl_minutes)
        return TokenResponse(access_token=token, expires_in=ttl, user=UserOut.model_validate(user))


@router.get("/auth/me", response_model=UserOut, summary="The signed-in user")
def me(request: Request, user: CurrentUser = Depends(get_current_user)) -> User:
    with request.app.state.db.session() as session:
        return session.get(User, user.id)


@router.get("/admin/users", response_model=list[UserOut], summary="List users (admin)")
def list_users(request: Request, _: CurrentUser = Depends(require_admin)) -> list[User]:
    with request.app.state.db.session() as session:
        return list(session.scalars(select(User).order_by(User.created_at)))


@router.post("/admin/users/{user_id}/deactivate", response_model=UserOut, summary="Deactivate a user (admin)")
def deactivate_user(user_id: str, request: Request, admin: CurrentUser = Depends(require_admin)) -> User:
    if user_id == admin.id:
        raise BadRequestError("You cannot deactivate your own account.")
    with request.app.state.db.session() as session:
        user = session.get(User, user_id)
        if user is None:
            raise BadRequestError("User not found.")
        user.is_active = False
        session.commit()
        return user
