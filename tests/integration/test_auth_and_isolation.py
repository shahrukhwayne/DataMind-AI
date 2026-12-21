import time

import jwt
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.auth import create_access_token, hash_password, verify_password
from app.main import create_app
from tests.conftest import PASSWORD, csv_bytes, register_and_login

URL = "/api/v1/datasets"
CSV = csv_bytes("a,b\n1,x\n2,y\n3,z\n")


def upload(client, name="d.csv", data=CSV):
    return client.post(URL, files={"file": (name, data, "text/csv")})


class TestPasswords:
    def test_hash_and_verify(self):
        h = hash_password("s3cret-pass")
        assert h.startswith("scrypt$") and "s3cret" not in h
        assert verify_password("s3cret-pass", h) and not verify_password("wrong", h)

    def test_salts_differ(self):
        assert hash_password("same-password") != hash_password("same-password")

    @pytest.mark.parametrize("stored", ["", "plain", "scrypt$1$2", "bcrypt$a$b$c$d$e"])
    def test_malformed_hash_never_verifies(self, stored):
        assert verify_password("x", stored) is False


class TestRegisterLogin:
    def test_register_login_me(self, anon_client):
        r = anon_client.post("/api/v1/auth/register", json={"email": "New@Example.com ", "password": PASSWORD})
        assert r.status_code == 201 and r.json()["email"] == "new@example.com"
        assert "password" not in r.text and "hash" not in r.text
        body = anon_client.post("/api/v1/auth/login", json={"email": "new@example.com", "password": PASSWORD}).json()
        me = anon_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
        assert me.status_code == 200 and me.json()["email"] == "new@example.com"

    def test_first_user_is_admin_second_is_not(self, anon_client):
        a = anon_client.post("/api/v1/auth/register", json={"email": "a@example.com", "password": PASSWORD}).json()
        b = anon_client.post("/api/v1/auth/register", json={"email": "b@example.com", "password": PASSWORD}).json()
        assert (a["role"], b["role"]) == ("admin", "user")

    def test_duplicate_email(self, anon_client):
        body = {"email": "a@example.com", "password": PASSWORD}
        anon_client.post("/api/v1/auth/register", json=body)
        r = anon_client.post("/api/v1/auth/register", json=body)
        assert r.status_code == 409 and r.json()["error"]["code"] == "conflict"

    @pytest.mark.parametrize(
        ("email", "password"), [("not-an-email", PASSWORD), ("a@b", PASSWORD), ("ok@example.com", "short")]
    )
    def test_invalid_registration(self, anon_client, email, password):
        assert anon_client.post("/api/v1/auth/register", json={"email": email, "password": password}).status_code == 400

    def test_wrong_password_and_unknown_user_look_identical(self, anon_client):
        anon_client.post("/api/v1/auth/register", json={"email": "a@example.com", "password": PASSWORD})
        wrong = anon_client.post("/api/v1/auth/login", json={"email": "a@example.com", "password": "nope-nope-nope"})
        unknown = anon_client.post(
            "/api/v1/auth/login", json={"email": "ghost@example.com", "password": "nope-nope-nope"}
        )
        assert wrong.status_code == unknown.status_code == 401
        assert wrong.json() == unknown.json()

    def test_registration_can_be_disabled(self, make_settings):
        with TestClient(create_app(make_settings(allow_registration=False)), raise_server_exceptions=False) as c:
            assert (
                c.post("/api/v1/auth/register", json={"email": "a@example.com", "password": PASSWORD}).status_code
                == 403
            )

    def test_login_is_rate_limited(self, make_settings):
        with TestClient(create_app(make_settings(login_rate_limit_per_minute=3)), raise_server_exceptions=False) as c:
            codes = [
                c.post("/api/v1/auth/login", json={"email": "a@example.com", "password": "x" * 9}).status_code
                for _ in range(5)
            ]
        assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]


class TestTokens:
    def test_missing_token(self, anon_client):
        r = anon_client.get(URL)
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"

    @pytest.mark.parametrize("header", ["Bearer garbage", "Bearer ", "Basic abc", "Bearer a.b.c"])
    def test_bad_tokens(self, anon_client, header):
        assert anon_client.get(URL, headers={"Authorization": header}).status_code == 401

    def test_expired_token(self, client, app):
        user_id = client.get("/api/v1/auth/me").json()["id"]
        token = jwt.encode(
            {"sub": user_id, "iat": int(time.time()) - 100, "exp": int(time.time()) - 10}, app.state.secret_key, "HS256"
        )
        r = client.get(URL, headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 401 and "expired" in r.json()["error"]["message"]

    def test_token_signed_with_other_key_rejected(self, client):
        user_id = client.get("/api/v1/auth/me").json()["id"]
        token, _ = create_access_token(user_id, "x" * 40, 5)
        assert client.get(URL, headers={"Authorization": f"Bearer {token}"}).status_code == 401

    def test_alg_none_token_rejected(self, client):
        user_id = client.get("/api/v1/auth/me").json()["id"]
        token = jwt.encode({"sub": user_id, "exp": int(time.time()) + 100}, None, algorithm="none")
        assert client.get(URL, headers={"Authorization": f"Bearer {token}"}).status_code == 401

    def test_token_for_deleted_user_rejected(self, client, app):

        token, _ = create_access_token("00000000-0000-0000-0000-000000000000", app.state.secret_key, 5)
        assert client.get(URL, headers={"Authorization": f"Bearer {token}"}).status_code == 401


class TestAdmin:
    def test_admin_lists_users_regular_user_cannot(self, client, other_client):
        assert {u["email"] for u in client.get("/api/v1/admin/users").json()} == {
            "owner@example.com",
            "other@example.com",
        }
        r = other_client.get("/api/v1/admin/users")
        assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"

    def test_deactivate_blocks_login_and_existing_tokens(self, client, other_client):
        other_id = other_client.get("/api/v1/auth/me").json()["id"]
        assert client.post(f"/api/v1/admin/users/{other_id}/deactivate").status_code == 200
        assert other_client.get(URL).status_code == 403
        login = client.post("/api/v1/auth/login", json={"email": "other@example.com", "password": PASSWORD})
        assert login.status_code == 403

    def test_admin_cannot_deactivate_self(self, client):
        me = client.get("/api/v1/auth/me").json()["id"]
        assert client.post(f"/api/v1/admin/users/{me}/deactivate").status_code == 400


class TestDatasetIsolation:
    def test_users_only_see_their_own_datasets(self, client, other_client):
        mine = upload(client).json()["dataset"]["id"]
        assert client.get(URL).json()[0]["id"] == mine
        assert other_client.get(URL).json() == []

    def test_other_users_cannot_read_modify_or_delete(self, client, other_client, settings):
        ds = upload(client).json()["dataset"]["id"]
        for method, path in [("get", ""), ("get", "/preview"), ("delete", "")]:
            r = getattr(other_client, method)(f"{URL}/{ds}{path}")
            assert r.status_code == 404 and r.json()["error"]["code"] == "dataset_not_found", (method, path)
        assert client.get(f"{URL}/{ds}").status_code == 200  # untouched
        assert len(list(settings.upload_dir.iterdir())) == 1

    def test_not_yours_is_indistinguishable_from_missing(self, client, other_client):
        ds = upload(client).json()["dataset"]["id"]
        theirs = other_client.get(f"{URL}/{ds}")
        missing = other_client.get(f"{URL}/00000000-0000-0000-0000-000000000000")
        assert (
            theirs.status_code == missing.status_code
            and theirs.json()["error"]["code"] == missing.json()["error"]["code"]
        )

    def test_same_filename_different_users(self, client, other_client):
        assert upload(client).status_code == 201 and upload(other_client).status_code == 201
        assert len(client.get(URL).json()) == 1 and len(other_client.get(URL).json()) == 1

    def test_upload_rate_limit(self, make_settings):
        with TestClient(create_app(make_settings(heavy_rate_limit_per_minute=2)), raise_server_exceptions=False) as c:
            register_and_login(c)
            assert [upload(c).status_code for _ in range(3)] == [201, 201, 429]


class TestSecurityHeaders:
    def test_headers_present(self, client):
        r = client.get(URL)
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
        assert r.headers["cache-control"] == "no-store" and "strict-transport-security" not in r.headers

    def test_hsts_in_production(self, make_settings):
        s = make_settings(app_env="production", secret_key="k" * 40)
        with TestClient(create_app(s)) as c:
            assert "strict-transport-security" in c.get("/health").headers

    def test_docs_can_be_disabled(self, make_settings):
        with TestClient(create_app(make_settings(enable_docs=False))) as c:
            assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


class TestProductionConfig:
    def test_production_requires_strong_secret(self, make_settings):
        with pytest.raises(ValueError, match="SECRET_KEY"):
            create_app(make_settings(app_env="production"))
        with pytest.raises(ValueError, match="32 characters"):
            create_app(make_settings(app_env="production", secret_key="short"))

    def test_secret_never_appears_in_repr(self):
        s = Settings(_env_file=None, anthropic_api_key="sk-ant-secret", secret_key="supersecretvalue" * 3)
        assert "sk-ant-secret" not in repr(s) and "supersecretvalue" not in repr(s)


class TestSchemaUpgrade:
    def test_old_module1_database_is_upgraded_in_place(self, tmp_path):
        """A DB created by Module 1 (no owner_id / cleaning columns) must keep working."""
        import sqlalchemy as sa

        from app.db.migrations import upgrade_schema

        engine = sa.create_engine(f"sqlite:///{tmp_path / 'old.db'}")
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "CREATE TABLE datasets (id VARCHAR(36) PRIMARY KEY, name VARCHAR(255),"
                    " original_filename VARCHAR(255),"
                    " stored_path VARCHAR(500), file_type VARCHAR(10), file_size INTEGER, row_count INTEGER,"
                    " col_count INTEGER, analytics_table VARCHAR(64) UNIQUE, source_sheet VARCHAR(255),"
                    " status VARCHAR(20), created_at DATETIME)"
                )
            )
            conn.execute(
                sa.text(
                    "INSERT INTO datasets VALUES ('x','n','f.csv','p','csv',1,1,1,'ds_aaaaaaaaaaaa',NULL,'ready',NULL)"
                )
            )
        upgrade_schema(engine)
        upgrade_schema(engine)  # idempotent
        cols = {c["name"] for c in sa.inspect(engine).get_columns("datasets")}
        assert {"owner_id", "cleaned_table", "cleaned_run_id"} <= cols
        with engine.connect() as conn:
            assert conn.execute(sa.text("SELECT COUNT(*) FROM datasets")).scalar_one() == 1  # data preserved
        assert "users" in sa.inspect(engine).get_table_names()
