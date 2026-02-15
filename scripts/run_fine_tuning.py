#!/usr/bin/env python3
"""
End-to-end fine-tuning workflow.

Runs the complete fine-tuning pipeline: validate training data, upload to
OpenAI, create a fine-tuning job, monitor progress, and optionally test
the resulting model.

Usage:
    python scripts/run_fine_tuning.py --training-file data/train.jsonl
    python scripts/run_fine_tuning.py --training-file data/train.jsonl --config config/default.yaml
    python scripts/run_fine_tuning.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.client import get_openai_client
from src.utils.config import load_config
from src.data.prepare import validate_jsonl
from src.data.upload import upload_training_file, wait_for_processing
from src.training.job import create_fine_tuning_job
from src.monitoring.tracker import monitor_job
from src.inference.chat import chat_with_model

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
        "--training-file",
        required=True,
        help="Path to the JSONL training data file",
    )
    parser.add_argument(
        "--validation-file",
        default=None,
        help="Optional path to a JSONL validation data file",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML configuration file (default: built-in defaults)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Base model to fine-tune (overrides config)",
    )
    parser.add_argument(
        "--suffix",
        default=None,
        help="Suffix for the fine-tuned model name",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip local JSONL validation before upload",
    )
    parser.add_argument(
        "--test-prompt",
        default=None,
        help="If set, send this prompt to the fine-tuned model after training completes",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Seconds between status polls (overrides config)",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    model = args.model or config["model"]
    suffix = args.suffix or config.get("suffix")
    poll_interval = args.poll_interval or config["monitoring"]["poll_interval_seconds"]

    # Step 1: Validate training data
    if not args.skip_validation:
        logger.info("Step 1: Validating training data...")
        is_valid, errors = validate_jsonl(args.training_file)
        if not is_valid:
            logger.error("Training file validation failed:")
            for err in errors:
                logger.error("  %s", err)
            sys.exit(1)
        logger.info("Validation passed.")
    else:
        logger.info("Step 1: Skipping local validation (--skip-validation)")

    # Initialize client
    client = get_openai_client()

    # Step 2: Upload training file
    logger.info("Step 2: Uploading training file...")
    file_obj = upload_training_file(client, args.training_file)
    file_id = file_obj.id

    # Step 3: Wait for processing
    logger.info("Step 3: Waiting for file processing...")
    wait_for_processing(client, file_id)

    # Upload validation file if provided
    validation_file_id = None
    if args.validation_file:
        logger.info("Uploading validation file...")
        val_file_obj = upload_training_file(client, args.validation_file)
        wait_for_processing(client, val_file_obj.id)
        validation_file_id = val_file_obj.id

    # Step 4: Create fine-tuning job
    logger.info("Step 4: Creating fine-tuning job...")
    method_config = config.get("method")
    job = create_fine_tuning_job(
        client,
        training_file_id=file_id,
        model=model,
        validation_file_id=validation_file_id,
        suffix=suffix,
        seed=config.get("seed"),
        method=method_config if method_config and method_config.get("type") else None,
    )

    # Step 5: Monitor job
    logger.info("Step 5: Monitoring fine-tuning job %s...", job.id)
    final_job = monitor_job(client, job.id, poll_interval=poll_interval)

    if final_job.status != "succeeded":
        logger.error("Fine-tuning did not succeed (status: %s)", final_job.status)
        sys.exit(1)

    fine_tuned_model = final_job.fine_tuned_model
    logger.info("Fine-tuned model ready: %s", fine_tuned_model)

    # Optional: test the model
    if args.test_prompt and fine_tuned_model:
        logger.info("Step 6: Testing fine-tuned model...")
        completion = chat_with_model(
            client,
            model=fine_tuned_model,
            messages=[{"role": "user", "content": args.test_prompt}],
        )
        response_text = completion.choices[0].message.content
        logger.info("Model response: %s", response_text)

    logger.info("Fine-tuning workflow completed successfully!")


if __name__ == "__main__":
    main()
