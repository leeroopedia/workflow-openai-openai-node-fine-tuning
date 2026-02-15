"""
Inference with a fine-tuned model.

Uses the Chat Completions API with a fine-tuned model identifier
to generate responses based on the customized model.
"""

import logging
from typing import Any, Dict, List, Optional

from openai import OpenAI
from openai.types.chat import ChatCompletion

logger = logging.getLogger(__name__)


def chat_with_model(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    stream: bool = False,
) -> ChatCompletion:
    """Send a chat completion request using a fine-tuned model.

    Args:
        client: Configured OpenAI client.
        model: Fine-tuned model ID (e.g. "ft:gpt-4o-mini:org:suffix:id").
        messages: Conversation messages in the standard format:
            [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
        temperature: Sampling temperature (0.0–2.0).
        max_tokens: Maximum tokens in the response.
        stream: Whether to stream the response (not supported in this function;
            use the streaming variant for real-time output).

    Returns:
        ChatCompletion response object.

    Example:
        >>> completion = chat_with_model(
        ...     client,
        ...     model="ft:gpt-4o-mini:my-org:custom:abc123",
        ...     messages=[
        ...         {"role": "system", "content": "You are a helpful assistant."},
        ...         {"role": "user", "content": "Hello!"},
        ...     ],
        ... )
        >>> print(completion.choices[0].message.content)
    """
    params: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        params["max_completion_tokens"] = max_tokens

    logger.info("Sending chat request to model %s", model)
    completion = client.chat.completions.create(**params)

    usage = completion.usage
    if usage:
        logger.info(
            "Response received (prompt=%d, completion=%d tokens)",
            usage.prompt_tokens,
            usage.completion_tokens,
        )

    return completion
