from pathlib import Path

from app.config import Settings

ROOT = Path(__file__).resolve().parents[2]


def test_defaults_derive_sqlite_urls_from_data_dir(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path)
    assert s.resolved_metadata_db_url == f"sqlite:///{tmp_path.as_posix()}/metadata.db"
    assert s.resolved_analytics_db_url == f"sqlite:///{tmp_path.as_posix()}/analytics.db"
    assert s.upload_dir == tmp_path / "uploads"
    assert s.max_upload_bytes == 50 * 1024 * 1024


def test_explicit_database_urls_win(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path, metadata_db_url="sqlite:///x.db", analytics_db_url="sqlite:///y.db")
    assert (s.resolved_metadata_db_url, s.resolved_analytics_db_url) == ("sqlite:///x.db", "sqlite:///y.db")


def test_environment_variables_override(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "7")
    monkeypatch.setenv("CORS_ORIGINS", "http://a.test, http://b.test")
    s = Settings(_env_file=None)
    assert s.max_upload_mb == 7 and s.cors_origin_list == ["http://a.test", "http://b.test"]


def test_env_example_file_is_valid():
    """The documented template must always load, so copying it is safe."""
    s = Settings(_env_file=ROOT / ".env.example")
    assert s.max_upload_mb == 50 and s.date_ambiguous_dayfirst is False and s.metadata_db_url == ""


def test_ensure_directories_creates_upload_dir(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path / "a" / "b")
    s.ensure_directories()
    assert s.upload_dir.is_dir()
