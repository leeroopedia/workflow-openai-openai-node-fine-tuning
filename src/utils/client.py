"""
OpenAI client initialization.

Creates and configures the OpenAI client instance used across the workflow.
The client reads the API key from the OPENAI_API_KEY environment variable
by default, with optional overrides for organization, project, and base URL.
"""

import os
import logging
from typing import Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


def get_openai_client(
    api_key: Optional[str] = None,
    organization: Optional[str] = None,
    project: Optional[str] = None,
    base_url: Optional[str] = None,
    max_retries: int = 2,
    timeout: float = 600.0,
) -> OpenAI:
    """Create and return a configured OpenAI client.

    Args:
        api_key: OpenAI API key. Defaults to OPENAI_API_KEY env var.
        organization: Organization ID. Defaults to OPENAI_ORG_ID env var.
        project: Project ID. Defaults to OPENAI_PROJECT_ID env var.
        base_url: API base URL override.
        max_retries: Maximum number of retries for failed requests.
        timeout: Request timeout in seconds.

    Returns:
        Configured OpenAI client instance.

    Raises:
        openai.AuthenticationError: If no valid API key is found.
    """
    client = OpenAI(
        api_key=api_key,
        organization=organization,
        project=project,
        base_url=base_url,
        max_retries=max_retries,
        timeout=timeout,
    )
    logger.info("OpenAI client initialized (org=%s, project=%s)", organization, project)
    return client
