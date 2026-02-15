#!/usr/bin/env python3
"""
Monitor an existing fine-tuning job.

Attach to a running fine-tuning job to stream events and track progress.
Useful for resuming monitoring after disconnection.

Usage:
    python scripts/monitor_job.py --job-id ftjob-abc123
    python scripts/monitor_job.py --job-id ftjob-abc123 --poll-interval 10
    python scripts/monitor_job.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.client import get_openai_client
from src.monitoring.tracker import monitor_job, get_job_status, list_checkpoints

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--job-id",
        required=True,
        help="Fine-tuning job ID to monitor (e.g. ftjob-abc123)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between status polls (default: 5)",
    )
    parser.add_argument(
        "--show-checkpoints",
        action="store_true",
        help="List checkpoints after job completes",
    )
    args = parser.parse_args()

    client = get_openai_client()

    # Show current status
    job = get_job_status(client, args.job_id)
    logger.info("Job %s — status: %s, model: %s", job.id, job.status, job.model)

    if job.status in {"succeeded", "failed", "cancelled"}:
        logger.info("Job already in terminal state: %s", job.status)
        if job.fine_tuned_model:
            logger.info("Fine-tuned model: %s", job.fine_tuned_model)
    else:
        # Monitor until completion
        job = monitor_job(client, args.job_id, poll_interval=args.poll_interval)

    # Show checkpoints
    if args.show_checkpoints:
        checkpoints = list_checkpoints(client, args.job_id)
        if checkpoints:
            logger.info("Checkpoints (%d):", len(checkpoints))
            for cp in checkpoints:
                metrics = cp.metrics
                logger.info(
                    "  Step %s — model: %s, train_loss: %s",
                    cp.step_number,
                    cp.fine_tuned_model_checkpoint,
                    getattr(metrics, "train_loss", "N/A"),
                )
        else:
            logger.info("No checkpoints available.")


if __name__ == "__main__":
    main()
