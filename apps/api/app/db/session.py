"""Database engine creation, schema initialization, and session lifecycle."""

from collections.abc import Generator

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings, normalize_database_url
from app.db import models  # noqa: F401
from app.db.base import Base

_ENGINE_CACHE: dict[str, Engine] = {}


def create_db_engine(settings: Settings | None = None) -> Engine:
    """Create or return a cached SQLAlchemy engine compatible with SQLite and Postgres."""
    cfg = settings or get_settings()
    url = normalize_database_url(cfg.database_url)
    if url in _ENGINE_CACHE and url != "sqlite:///:memory:":
        return _ENGINE_CACHE[url]

    connect_args: dict[str, object] = {}
    engine_kwargs: dict[str, object] = {"future": True}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    else:
        engine_kwargs["pool_pre_ping"] = True
        engine_kwargs["pool_recycle"] = 300
    engine = create_engine(url, connect_args=connect_args, **engine_kwargs)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn: object, _record: object) -> None:
            cursor = dbapi_conn.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    if url != "sqlite:///:memory:":
        _ENGINE_CACHE[url] = engine
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return configured Session factory bound to the given engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _ensure_additive_columns(engine: Engine) -> None:
    """Apply backward-compatible additive columns on existing pre-Phase-11 databases."""
    inspector = inspect(engine)
    additions = {
        "resumes": {"cloud_consent_at": "TIMESTAMP", "cloud_consent_provider": "VARCHAR(64)"},
        "answers": {"raw_transcript": "TEXT", "confirmed_transcript": "TEXT"},
        "scores": {"correctness": "FLOAT", "concept_coverage": "FLOAT", "practical_understanding": "FLOAT"},
    }
    for table, columns in additions.items():
        if table not in inspector.get_table_names():
            continue
        existing = {column["name"] for column in inspector.get_columns(table)}
        with engine.begin() as conn:
            for name, sql_type in columns.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}"))
    if "scores" not in inspector.get_table_names():
        return
    cols = {col["name"] for col in inspector.get_columns("scores")}
    if "judge_provider" not in cols:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "ALTER TABLE scores "
                    "ADD COLUMN judge_provider VARCHAR(32) NOT NULL DEFAULT 'unknown'"
                )
            )


def init_db(settings: Settings | None = None) -> Engine:
    """Ensure ORM tables exist for the configured database URL."""
    engine = create_db_engine(settings)
    Base.metadata.create_all(bind=engine)
    _ensure_additive_columns(engine)
    return engine


def check_database_ready(settings: Settings | None = None) -> bool:
    """Execute a lightweight SELECT 1 query to verify DB connectivity."""
    engine = create_db_engine(settings)
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True


def get_db(settings: Settings | None = None) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session."""
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    db = factory()
    try:
        yield db
    finally:
        db.close()
