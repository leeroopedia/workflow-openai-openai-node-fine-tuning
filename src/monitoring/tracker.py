"""
Fine-tuning job progress monitoring.

Tracks job status, streams training events, and retrieves checkpoints
through polling the OpenAI fine-tuning API.
"""

import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from openai import OpenAI
from openai.types.fine_tuning import FineTuningJob, FineTuningJobEvent
from openai.types.fine_tuning.jobs import FineTuningJobCheckpoint

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {"succeeded", "failed", "cancelled"}


def get_job_status(client: OpenAI, job_id: str) -> FineTuningJob:
    """Retrieve the current status of a fine-tuning job.

    Args:
        client: Configured OpenAI client.
        job_id: The fine-tuning job ID.

    Returns:
        FineTuningJob with current status and metadata.
    """
    return client.fine_tuning.jobs.retrieve(job_id)


def list_job_events(
    client: OpenAI,
    job_id: str,
    limit: int = 100,
) -> List[FineTuningJobEvent]:
    """List recent events for a fine-tuning job.

    Args:
        client: Configured OpenAI client.
        job_id: The fine-tuning job ID.
        limit: Maximum number of events to return.

    Returns:
        List of FineTuningJobEvent objects.
    """
    response = client.fine_tuning.jobs.list_events(job_id, limit=limit)
    return list(response)


def list_checkpoints(
    client: OpenAI,
    job_id: str,
) -> List[FineTuningJobCheckpoint]:
    """List checkpoints for a fine-tuning job.

    Args:
        client: Configured OpenAI client.
        job_id: The fine-tuning job ID.

    Returns:
        List of FineTuningJobCheckpoint objects with metrics.
    """
    response = client.fine_tuning.jobs.checkpoints.list(job_id)
    return list(response)


def monitor_job(
    client: OpenAI,
    job_id: str,
    poll_interval: float = 5.0,
    on_event: Optional[Callable[[FineTuningJobEvent], None]] = None,
    on_status_change: Optional[Callable[[str, str], None]] = None,
) -> FineTuningJob:
    """Monitor a fine-tuning job until it reaches a terminal state.

    Polls the job status and streams new events at the configured interval.
    Returns the final job object once it succeeds, fails, or is cancelled.

    Args:
        client: Configured OpenAI client.
        job_id: The fine-tuning job ID.
        poll_interval: Seconds between poll cycles.
        on_event: Optional callback invoked for each new event.
        on_status_change: Optional callback invoked when status changes,
            receives (old_status, new_status).

    Returns:
        The final FineTuningJob object.
    """
    seen_events: Dict[str, bool] = {}
    last_status: Optional[str] = None

    logger.info("Monitoring fine-tuning job %s...", job_id)

    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        current_status = job.status

        # Notify on status change
        if last_status is not None and current_status != last_status:
            logger.info("Job %s: %s -> %s", job_id, last_status, current_status)
            if on_status_change:
                on_status_change(last_status, current_status)
        last_status = current_status

        # Fetch and process new events
        events = client.fine_tuning.jobs.list_events(job_id, limit=100)
        for event in events:
            if event.id not in seen_events:
                seen_events[event.id] = True
                ts = datetime.fromtimestamp(event.created_at, tz=timezone.utc)
                logger.info(
                    "[%s] %s: %s",
                    ts.strftime("%H:%M:%S"),
                    event.level,
                    event.message,
                )
                if on_event:
                    on_event(event)

        # Check for terminal state
        if current_status in TERMINAL_STATUSES:
            if current_status == "succeeded":
                logger.info(
                    "Job %s succeeded! Fine-tuned model: %s",
                    job_id,
                    job.fine_tuned_model,
                )
            elif current_status == "failed":
                error_msg = job.error.message if job.error else "unknown"
                logger.error("Job %s failed: %s", job_id, error_msg)
            else:
                logger.warning("Job %s was cancelled", job_id)
            return job

        time.sleep(poll_interval)
