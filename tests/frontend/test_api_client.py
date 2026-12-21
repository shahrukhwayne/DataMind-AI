import json

import httpx
import pytest

from api_client import ApiClient, ApiError


def client_with(handler) -> ApiClient:
    return ApiClient(base_url="http://backend.test", transport=httpx.MockTransport(handler))


def test_health_success():
    c = client_with(lambda req: httpx.Response(200, json={"status": "ok"}))
    assert c.health() == {"status": "ok"}


def test_upload_sends_multipart_file_with_mime_type():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["ctype"] = req.headers["content-type"]
        seen["body"] = req.content
        return httpx.Response(201, json={"dataset": {"id": "1"}})

    result = client_with(handler).upload("data.csv", b"a,b\n1,2\n")
    assert result["dataset"]["id"] == "1"
    assert seen["url"] == "http://backend.test/api/v1/datasets"
    assert seen["ctype"].startswith("multipart/form-data")
    assert b'filename="data.csv"' in seen["body"] and b"text/csv" in seen["body"] and b"a,b" in seen["body"]


def test_preview_passes_paging_params():
    seen = {}
    client_with(lambda r: (seen.update(q=dict(r.url.params)), httpx.Response(200, json={}))[1]).preview(
        "abc", limit=50, offset=100
    )
    assert seen["q"] == {"limit": "50", "offset": "100", "source": "auto"}


def test_delete_returns_none_on_204():
    assert client_with(lambda r: httpx.Response(204)).delete_dataset("abc") is None


def test_backend_error_envelope_becomes_api_error():
    body = {"error": {"code": "file_too_large", "message": "File is larger than the 50 MB upload limit."}}
    c = client_with(lambda r: httpx.Response(413, json=body))
    with pytest.raises(ApiError) as exc:
        c.upload("x.csv", b"1")
    assert (
        exc.value.message == body["error"]["message"]
        and exc.value.code == "file_too_large"
        and exc.value.status_code == 413
    )


def test_fastapi_validation_error_is_friendly():
    c = client_with(
        lambda r: httpx.Response(422, json={"detail": [{"loc": ["body", "file"], "msg": "Field required"}]})
    )
    with pytest.raises(ApiError, match="check the inputs"):
        c.upload("x.csv", b"1")


def test_non_json_error_is_handled():
    c = client_with(lambda r: httpx.Response(502, text="<html>Bad gateway</html>"))
    with pytest.raises(ApiError, match="HTTP 502"):
        c.health()


def test_connection_refused_message_names_the_backend():
    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError, match=r"Cannot reach the backend at http://backend\.test"):
        client_with(handler).health()


def test_timeout_message():
    def handler(req):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ApiError, match="too long"):
        client_with(handler).health()


def test_base_url_from_environment(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://example.org:9000/")
    assert ApiClient().base_url == "http://example.org:9000"


def test_unknown_extension_uses_generic_mime():
    seen = {}
    client_with(lambda r: (seen.update(b=r.content), httpx.Response(201, json={}))[1]).upload("weird", b"x")
    assert b"application/octet-stream" in seen["b"]


def test_error_json_without_envelope():
    c = client_with(lambda r: httpx.Response(500, content=json.dumps({"oops": 1})))
    with pytest.raises(ApiError, match="HTTP 500"):
        c.list_datasets()
