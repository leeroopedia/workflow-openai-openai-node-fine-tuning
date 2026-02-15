"""
Fine-tuning job creation.

Creates a fine-tuning job on the OpenAI API with the specified base model,
training file, and optional hyperparameters and method configuration.
"""

import logging
from typing import Any, Dict, Optional

from openai import OpenAI
from openai.types.fine_tuning import FineTuningJob

logger = logging.getLogger(__name__)


def create_fine_tuning_job(
    client: OpenAI,
    training_file_id: str,
    model: str = "gpt-4o-mini",
    validation_file_id: Optional[str] = None,
    suffix: Optional[str] = None,
    seed: Optional[int] = None,
    method: Optional[Dict[str, Any]] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> FineTuningJob:
    """Create a fine-tuning job.

    Args:
        client: Configured OpenAI client.
        training_file_id: ID of the uploaded training file.
        model: Base model to fine-tune (e.g. "gpt-4o-mini", "gpt-3.5-turbo").
        validation_file_id: Optional ID of a validation file for held-out eval.
        suffix: Optional suffix appended to the fine-tuned model name.
        seed: Optional seed for reproducibility.
        method: Optional training method configuration dict with keys:
            - type: "supervised" | "dpo" | "reinforcement"
            - supervised/dpo/reinforcement: method-specific hyperparameters
        hyperparameters: Optional legacy hyperparameters dict with keys:
            - n_epochs: Number of training epochs (int or "auto")
            - batch_size: Batch size (int or "auto")
            - learning_rate_multiplier: LR scaling factor (float or "auto")

    Returns:
        FineTuningJob object with job ID and initial status.

    Raises:
        openai.APIError: If job creation fails.
    """
    params: Dict[str, Any] = {
        "model": model,
        "training_file": training_file_id,
    }

    if validation_file_id:
        params["validation_file"] = validation_file_id

    if suffix:
        params["suffix"] = suffix

    if seed is not None:
        params["seed"] = seed

    if method:
        params["method"] = method
    elif hyperparameters:
        params["hyperparameters"] = hyperparameters

    logger.info(
        "Creating fine-tuning job (model=%s, training_file=%s)",
        model,
        training_file_id,
    )
    job = client.fine_tuning.jobs.create(**params)

    logger.info(
        "Fine-tuning job created: %s (status: %s)",
        job.id,
        job.status,
    )
    return job
