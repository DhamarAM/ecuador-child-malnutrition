"""Retry and circuit breaker for every external call (LLMs, embeddings, storage).

A retry rides out a transient failure (a 429 quota window, a 503 blip); a circuit
breaker stops hammering a provider that is clearly down, so a request fails fast
instead of waiting through every retry. Each provider gets its own breaker, so an
outage of one LLM never blocks calls to another.
"""

import threading
from collections.abc import Callable
from time import monotonic
from typing import TypeVar

from loguru import logger
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

T = TypeVar("T")

# Short backoff (2s, 4s, 8s... up to 30s): calls here serve API requests, so the
# total wait has to stay well inside the Cloud Run request timeout.
RETRY_ATTEMPTS = 4
RETRY_INITIAL_WAIT_S = 2
RETRY_MAX_WAIT_S = 30

FAILURE_THRESHOLD = 5
RESET_TIMEOUT_S = 60.0


class CircuitOpenError(RuntimeError):
    """Raised without calling the provider while its circuit is open."""


class CircuitBreaker:
    """Opens after consecutive failures and lets one trial call through after a pause.

    States: closed (calls pass), open (calls fail immediately for ``reset_timeout_s``),
    half-open (one trial call; success closes the circuit, failure reopens it).
    """

    def __init__(self, name: str, failure_threshold: int = FAILURE_THRESHOLD, reset_timeout_s: float = RESET_TIMEOUT_S):
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        """Whether calls are currently rejected without reaching the provider."""
        with self._lock:
            if self._opened_at is None:
                return False
            # After the pause the circuit is half-open: the next call is the trial
            return monotonic() - self._opened_at < self.reset_timeout_s

    def call(self, func: Callable[[], T]) -> T:
        """Run ``func`` through the breaker.

        Raises:
            CircuitOpenError: If the circuit is open.
        """
        if self.is_open:
            raise CircuitOpenError(f"Circuit '{self.name}' is open; provider calls are paused")
        try:
            result = func()
        except Exception:
            self._record_failure()
            raise
        self._record_success()
        return result

    def _record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                if self._opened_at is None:
                    logger.warning("Circuit '{}' opened after {} failures", self.name, self._failures)
                self._opened_at = monotonic()

    def _record_success(self) -> None:
        with self._lock:
            if self._opened_at is not None:
                logger.info("Circuit '{}' closed", self.name)
            self._failures = 0
            self._opened_at = None


_breakers: dict[str, CircuitBreaker] = {}
_breakers_lock = threading.Lock()


def breaker_for(name: str) -> CircuitBreaker:
    """The process-wide breaker of one provider, created on first use."""
    with _breakers_lock:
        if name not in _breakers:
            _breakers[name] = CircuitBreaker(name)
        return _breakers[name]


def _log_retry(retry_state: RetryCallState) -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "Transient error ({}); retry {} of {}",
        type(exc).__name__,
        retry_state.attempt_number,
        RETRY_ATTEMPTS - 1,
    )


def call_external(name: str, func: Callable[[], T], is_transient: Callable[[BaseException], bool]) -> T:
    """Call a provider with retries on transient errors, behind its circuit breaker.

    The retry wraps the breaker, so every failed attempt counts towards opening the
    circuit, and an open circuit is never retried (it is not transient).

    Args:
        name: Provider name; selects the breaker (e.g. ``"llm:claude"``).
        func: Zero-argument callable that performs one request. It must set its own
            timeout: the SDK clients here are all built with one.
        is_transient: Whether an exception is worth retrying (429, 5xx, timeouts).

    Returns:
        Whatever ``func`` returns.
    """
    breaker = breaker_for(name)

    @retry(
        retry=retry_if_exception(is_transient),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT_S, max=RETRY_MAX_WAIT_S),
        stop=stop_after_attempt(RETRY_ATTEMPTS),
        before_sleep=_log_retry,
        reraise=True,
    )
    def attempt() -> T:
        return breaker.call(func)

    return attempt()
