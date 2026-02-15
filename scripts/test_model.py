#!/usr/bin/env python3
"""
Test a fine-tuned model interactively.

Send prompts to a fine-tuned model and see responses.
Supports both single-shot and interactive conversation modes.

Usage:
    python scripts/test_model.py --model ft:gpt-4o-mini:org:suffix:id --prompt "Hello!"
    python scripts/test_model.py --model ft:gpt-4o-mini:org:suffix:id --interactive
    python scripts/test_model.py --help
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.client import get_openai_client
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
        "--model",
        required=True,
        help="Fine-tuned model ID (e.g. ft:gpt-4o-mini:org:suffix:id)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Single prompt to send to the model",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="System message to prepend to the conversation",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens in the response",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive chat session",
    )
    args = parser.parse_args()

    if not args.prompt and not args.interactive:
        parser.error("Provide --prompt or --interactive")

    client = get_openai_client()

    if args.interactive:
        _interactive_mode(client, args)
    else:
        _single_prompt(client, args)


def _single_prompt(client, args) -> None:
    """Send a single prompt and print the response."""
    messages: List[Dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    completion = chat_with_model(
        client,
        model=args.model,
        messages=messages,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    print(completion.choices[0].message.content)


def _interactive_mode(client, args) -> None:
    """Run an interactive chat loop."""
    messages: List[Dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    print(f"Chatting with {args.model} (type 'quit' to exit)")
    print("-" * 50)

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        completion = chat_with_model(
            client,
            model=args.model,
            messages=messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        assistant_msg = completion.choices[0].message.content
        messages.append({"role": "assistant", "content": assistant_msg})
        print(f"Assistant: {assistant_msg}")


if __name__ == "__main__":
    main()
