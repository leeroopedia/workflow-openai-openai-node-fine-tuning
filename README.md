# OpenAI Fine-Tuning Workflow

> Train a custom OpenAI model on your own data — from dataset upload through job monitoring to inference — using the OpenAI Python SDK.

## Overview

### What is this?

A complete, runnable pipeline for fine-tuning OpenAI language models on custom training data. It handles every step of the process: validating your training file, uploading it to OpenAI, creating a fine-tuning job, monitoring progress with live event streaming, and testing the resulting model.

### Why use this?

Fine-tuning lets you customize a base model (like `gpt-4o-mini`) to reliably follow domain-specific patterns that prompt engineering alone cannot achieve. Without this workflow, you would need to manually orchestrate file uploads, poll job status, handle errors, and stitch together multiple API calls. This project wraps the entire lifecycle into a single command with sensible defaults.

### When to use this?

Use this when prompt engineering and few-shot examples are not enough to get consistent behavior from a base model. Fine-tuning is the right choice when you have domain-specific training data in conversation format and need the model to internalize patterns rather than rely on in-context examples.

**Example use cases:**
- Training a customer support bot that matches your company's tone and knowledge base
- Building a domain-specific classifier (e.g., legal, medical, financial document triage)
- Teaching a model a consistent output format or style for content generation
- Creating a specialized coding assistant trained on your internal codebase patterns

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key with fine-tuning permissions
- A JSONL training file in the [chat completions format](https://platform.openai.com/docs/guides/fine-tuning)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openai-openai-node-fine-tuning.git
cd workflow-openai-openai-node-fine-tuning
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY="sk-..."
```

### Basic Usage

```bash
# Run the full pipeline with sample data
python scripts/run_fine_tuning.py --training-file examples/sample_training_data.jsonl

# With a custom config and model suffix
python scripts/run_fine_tuning.py \
  --training-file examples/sample_training_data.jsonl \
  --config config/default.yaml \
  --suffix "my-custom-bot"

# Validate data without uploading
python scripts/validate_data.py --file examples/sample_training_data.jsonl
```

---

## Project Structure

```
workflow-openai-openai-node-fine-tuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default hyperparameters and settings
│   └── example_dpo.yaml          # Example DPO training config
├── src/
│   ├── __init__.py
│   ├── data/                     # Step 1-2: Data preparation and upload
│   │   ├── __init__.py
│   │   ├── prepare.py            # JSONL validation and file generation
│   │   └── upload.py             # File upload and processing verification
│   ├── training/                 # Step 3: Job creation
│   │   ├── __init__.py
│   │   └── job.py                # Fine-tuning job creation with method config
│   ├── monitoring/               # Step 4: Progress tracking
│   │   ├── __init__.py
│   │   └── tracker.py            # Job polling, event streaming, checkpoints
│   ├── inference/                # Step 5: Model usage
│   │   ├── __init__.py
│   │   └── chat.py               # Chat completions with the fine-tuned model
│   └── utils/                    # Shared utilities
│       ├── __init__.py
│       ├── client.py             # OpenAI client initialization
│       └── config.py             # YAML configuration loader
├── scripts/
│   ├── run_fine_tuning.py        # End-to-end pipeline entry point
│   ├── monitor_job.py            # Attach to an existing job
│   ├── test_model.py             # Test a fine-tuned model (single or interactive)
│   └── validate_data.py          # Validate JSONL without uploading
├── examples/
│   └── sample_training_data.jsonl  # Example training data (sarcastic chatbot)
└── tests/
    ├── __init__.py
    ├── test_prepare.py           # Data validation tests
    └── test_config.py            # Configuration loading tests
```

**Why this structure?** The `src/` directories mirror the five fine-tuning workflow steps (data → training → monitoring → inference), making it clear which code handles which phase. Scripts in `scripts/` serve as entry points, while `config/` keeps hyperparameters separate from code.

---

## Configuration

All settings live in YAML files under `config/`. CLI flags override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Base model to fine-tune | `gpt-4o-mini` |
| `suffix` | Suffix for the fine-tuned model name | `null` |
| `seed` | Random seed for reproducibility | `null` (auto) |
| `method.type` | Training method: `supervised`, `dpo`, or `reinforcement` | `supervised` |
| `method.supervised.hyperparameters.n_epochs` | Number of training epochs | `auto` |
| `method.supervised.hyperparameters.batch_size` | Training batch size | `auto` |
| `method.supervised.hyperparameters.learning_rate_multiplier` | LR scaling factor | `auto` |
| `monitoring.poll_interval_seconds` | Seconds between job status polls | `5` |

### Example: Custom Configuration

```yaml
# config/my_experiment.yaml
model: "gpt-4o-mini"
suffix: "customer-support-v2"
seed: 42

method:
  type: "supervised"
  supervised:
    hyperparameters:
      n_epochs: 3
      batch_size: 4
      learning_rate_multiplier: 0.1

monitoring:
  poll_interval_seconds: 10
```

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Training Data

Your training file must be JSONL with one example per line in the chat completions format:

```json
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi! How can I help?"}]}
```

Validate before uploading:

```bash
python scripts/validate_data.py --file your_data.jsonl
```

Or generate a training file programmatically:

```python
from src.data.prepare import prepare_training_file

examples = [
    {"user": "What's your return policy?", "assistant": "You can return items within 30 days..."},
    {"user": "Do you ship internationally?", "assistant": "Yes, we ship to over 50 countries..."},
]
prepare_training_file(examples, "train.jsonl", system_prompt="You are a customer support agent.")
```

#### 2. Run the Fine-Tuning Pipeline

```bash
python scripts/run_fine_tuning.py \
  --training-file train.jsonl \
  --config config/default.yaml \
  --suffix "support-bot" \
  --test-prompt "What's your return policy?"
```

The script will:
1. Validate the JSONL file locally
2. Upload it to OpenAI
3. Wait for server-side processing
4. Create the fine-tuning job
5. Stream training events until completion
6. Optionally test the model with `--test-prompt`

#### 3. Monitor an Existing Job

If you need to reconnect to a running job:

```bash
python scripts/monitor_job.py --job-id ftjob-abc123 --show-checkpoints
```

#### 4. Test the Fine-Tuned Model

```bash
# Single prompt
python scripts/test_model.py \
  --model "ft:gpt-4o-mini:my-org:support-bot:abc123" \
  --prompt "What's your return policy?" \
  --system "You are a customer support agent."

# Interactive chat session
python scripts/test_model.py \
  --model "ft:gpt-4o-mini:my-org:support-bot:abc123" \
  --interactive
```

### Advanced Options

| Flag | Script | Description |
|------|--------|-------------|
| `--skip-validation` | `run_fine_tuning.py` | Skip local JSONL validation |
| `--validation-file` | `run_fine_tuning.py` | Path to held-out validation data |
| `--test-prompt` | `run_fine_tuning.py` | Test the model after training |
| `--show-checkpoints` | `monitor_job.py` | List training checkpoints with metrics |
| `--interactive` | `test_model.py` | Start an interactive chat session |
| `--temperature` | `test_model.py` | Sampling temperature (0.0-2.0) |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Your OpenAI API key (required) |
| `OPENAI_ORG_ID` | Organization ID (optional) |
| `OPENAI_PROJECT_ID` | Project ID (optional) |
| `OPENAI_BASE_URL` | API base URL override (optional) |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses type hints throughout. Check types with:

```bash
pip install mypy
mypy src/
```

---

## Training Data Format

OpenAI fine-tuning expects JSONL files where each line contains a `messages` array in the chat completions format:

```jsonl
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

**Requirements:**
- Each example must have at least one `user` and one `assistant` message
- `system` messages are optional but recommended for consistent behavior
- Valid roles: `system`, `user`, `assistant`
- Minimum 10 examples required by OpenAI (50-100+ recommended)

---

## References

- [OpenAI Fine-Tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
- [OpenAI API Reference — Fine-Tuning](https://platform.openai.com/docs/api-reference/fine-tuning)
- [OpenAI Node.js/Python SDK](https://github.com/openai/openai-node)
- [Training Data Format](https://platform.openai.com/docs/api-reference/fine-tuning/chat-input)

---

## License

MIT
