from __future__ import annotations

import asyncio
import signal
import sys

import structlog

from src.db.session import health_check, init_db
from src.scheduler import Scheduler

logger = structlog.get_logger(__name__)


def _configure_logging() -> None:
    import logging
    from src.config import settings

    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, settings.log_level),
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
            structlog.dev.ConsoleRenderer() if not settings.is_production
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level)
        ),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
    )


async def _startup_health_checks() -> bool:
    """Verify all external dependencies before starting the scheduler."""
    logger.info("running startup health checks...")

    # Database
    db_ok = await health_check()
    logger.info("health check: database", ok=db_ok)
    if not db_ok:
        logger.error("database unavailable — cannot start")
        return False

    # Redis
    try:
        import redis.asyncio as aioredis
        from src.config import settings
        redis_client = aioredis.from_url(settings.redis_url)
        await redis_client.ping()
        await redis_client.aclose()
        logger.info("health check: redis", ok=True)
    except Exception as e:
        logger.warning("health check: redis failed", error=str(e))
        # Non-fatal: dedup will fail open if Redis is down

    # Slack
    try:
        from src.notifiers.slack_notifier import SlackNotifier
        slack_ok = await SlackNotifier().health_check()
        logger.info("health check: slack", ok=slack_ok)
    except Exception as e:
        logger.warning("health check: slack failed", error=str(e))

    return True


async def main() -> None:
    _configure_logging()
    logger.info("invest-su starting up")

    # Initialize database schema
    await init_db()

    # Pre-flight checks
    healthy = await _startup_health_checks()
    if not healthy:
        sys.exit(1)

    scheduler = Scheduler()

    # Graceful shutdown on SIGINT / SIGTERM
    loop = asyncio.get_running_loop()
    shutdown_event = asyncio.Event()

    def _handle_signal(sig: signal.Signals) -> None:
        logger.info("shutdown signal received", signal=sig.name)
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _handle_signal, sig)

    await scheduler.start()
    logger.info("invest-su running — press Ctrl+C to stop")

    # Run Slack listener (Socket Mode) concurrently — only if token is configured
    listener_task = None
    if settings.slack_app_token and scheduler._listener:
        listener_task = asyncio.create_task(scheduler._listener.start())

    await shutdown_event.wait()

    if listener_task:
        listener_task.cancel()

    logger.info("shutting down gracefully...")
    await scheduler.stop()
    logger.info("invest-su stopped")


if __name__ == "__main__":
    asyncio.run(main())
