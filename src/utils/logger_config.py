import json
import os
import threading
import traceback as traceback_module
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from time import perf_counter, time
from typing import TYPE_CHECKING

import psutil
from loguru import logger

if TYPE_CHECKING:
    from loguru import Message, Record


def configure_logger() -> None:
    """Configure Loguru to print one JSON object per log line.

    Cloud Run (and CloudWatch, when the image runs on AWS) parse JSON lines from
    stdout into structured entries, so the severity, the Correlation ID and any
    ``extra`` field become searchable without a logging agent. Only called in
    staging/production: locally the default human-readable sink is easier to read.
    """
    logger.remove()

    def serialize(record: "Record") -> str:
        subset = {
            "timestamp": record["time"].timestamp(),
            "severity": record["level"].name,
            "module": record["name"],
            "message": record["message"],
            **record["extra"],
        }
        # Without this the traceback of logger.exception() would be dropped
        exception = record["exception"]
        if exception is not None:
            subset["traceback"] = "".join(
                traceback_module.format_exception(exception.type, exception.value, exception.traceback)
            )
        return json.dumps(subset, default=str)

    def sink(message: "Message") -> None:
        print(serialize(message.record))

    logger.add(sink)


def new_correlation_id() -> str:
    """A new Correlation ID for a job run or a request without one."""
    return uuid.uuid4().hex


@contextmanager
def traced(span_name: str, **attributes: object) -> Iterator[None]:
    """Log the start, end and duration of one unit of work as a span.

    Every line carries the Correlation ID bound by the caller (request middleware
    or job entrypoint), so the spans of one execution can be followed in order
    across retrieval, embedding and LLM calls.

    Args:
        span_name: Name of the unit of work, e.g. ``"llm.generate"``.
        **attributes: Identifiers to attach (provider, model, counts). Never pass
            document text, prompts or personal data.
    """
    start = perf_counter()
    logger.debug("[SPAN] start {}", span_name, **attributes)
    status = "ok"
    try:
        yield
    except Exception:
        status = "error"
        raise
    finally:
        duration_ms = (perf_counter() - start) * 1000
        logger.info(
            "[SPAN] end {} status={} duration_ms={:.1f}",
            span_name,
            status,
            duration_ms,
            span=span_name,
            **attributes,
        )


def logs_metrics(process: psutil.Process, start_time: float, start_ts: datetime, label: str) -> None:
    """Emit ``[METRICS]`` timing and memory lines for one unit of work.

    Args:
        process: A ``psutil.Process`` for the current process (memory source).
        start_time: ``time.time()`` captured when the unit of work started.
        start_ts: ``datetime`` captured when the unit of work started.
        label: Identifier for the unit of work, shown in each log line.
    """
    mem_used = process.memory_info().rss / 1024**2  # MB
    duration = time() - start_time
    end_ts = datetime.now(UTC)

    logger.info(f"[METRICS] {label}: thread={threading.get_ident()} | instance={os.environ.get('K_REVISION')}")
    logger.info(f"[METRICS] {label}: started_at={start_ts} | ended_at={end_ts}")
    logger.info(f"[METRICS] {label}: memory={mem_used:.2f}MB | duration={duration:.2f}s")
