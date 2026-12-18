from guardrails.call_tracing.sqlite_trace_handler import (
    SQLiteTraceHandler,
    TIME_BETWEEN_CLEANUPS,
)


def _insert_rows(handler: SQLiteTraceHandler, count: int) -> None:
    with handler.db:
        for i in range(count):
            handler.db.execute(
                SQLiteTraceHandler.INSERT_COMMAND,
                dict(
                    guard_name=f"guard_{i}",
                    start_time=float(i),
                    end_time=float(i + 1),
                    prevalidate_text=f"pre_{i}",
                    postvalidate_text=f"post_{i}",
                    exception_message="",
                ),
            )


def _row_count(handler: SQLiteTraceHandler) -> int:
    return handler.db.execute("SELECT COUNT(*) FROM guard_logs;").fetchone()[0]


def test_truncate_throttled_within_cleanup_interval(tmp_path, monkeypatch):
    db_path = tmp_path / "trace.db"
    monkeypatch.setattr(
        "guardrails.call_tracing.sqlite_trace_handler.time.time", lambda: 100.0
    )
    handler = SQLiteTraceHandler(db_path, read_mode=False)
    try:
        _insert_rows(handler, 5)
        monkeypatch.setattr(
            "guardrails.call_tracing.sqlite_trace_handler.time.time",
            lambda: 100.0 + TIME_BETWEEN_CLEANUPS - 1.0,
        )

        handler._truncate(force=False, keep_n=1)

        assert _row_count(handler) == 5
        assert handler.last_cleanup == 100.0
    finally:
        handler.db.close()


def test_truncate_runs_after_cleanup_interval(tmp_path, monkeypatch):
    db_path = tmp_path / "trace.db"
    monkeypatch.setattr(
        "guardrails.call_tracing.sqlite_trace_handler.time.time", lambda: 100.0
    )
    handler = SQLiteTraceHandler(db_path, read_mode=False)
    try:
        _insert_rows(handler, 5)
        new_time = 100.0 + TIME_BETWEEN_CLEANUPS + 1.0
        monkeypatch.setattr(
            "guardrails.call_tracing.sqlite_trace_handler.time.time",
            lambda: new_time,
        )

        handler._truncate(force=False, keep_n=1)

        assert _row_count(handler) == 2
        assert handler.last_cleanup == new_time
    finally:
        handler.db.close()


def test_truncate_force_bypasses_cleanup_interval(tmp_path, monkeypatch):
    db_path = tmp_path / "trace.db"
    monkeypatch.setattr(
        "guardrails.call_tracing.sqlite_trace_handler.time.time", lambda: 100.0
    )
    handler = SQLiteTraceHandler(db_path, read_mode=False)
    try:
        _insert_rows(handler, 5)
        new_time = 100.0 + 1.0
        monkeypatch.setattr(
            "guardrails.call_tracing.sqlite_trace_handler.time.time",
            lambda: new_time,
        )

        handler._truncate(force=True, keep_n=1)

        assert _row_count(handler) == 2
        assert handler.last_cleanup == new_time
    finally:
        handler.db.close()
