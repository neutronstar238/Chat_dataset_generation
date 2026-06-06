# Contributing to Chat Dataset Generation

Thanks for your interest in contributing. This project aims to be a lightweight, practical toolkit for generating, validating, and exporting multi-turn chat datasets for LLM research and fine-tuning.

## Getting started

1. Fork the repository and clone it locally.
2. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and configure it for your environment.
4. Run the existing tests to make sure everything works:

```bash
pytest
```

## What to work on

Good first contributions include:

- Adding prompt templates for new conversation scenarios (education, coding, customer support, etc.).
- Improving validation checks (schema validation, duplicate detection, safety flags).
- Adding unit tests for validators and exporters.
- Documenting example workflows.
- Adding exporters for additional output formats.
- Improving error messages and CLI usability.
- Adding small demo datasets (non-sensitive, synthetic examples).

If you are unsure where to start, look for issues labeled `good first issue` or open a discussion thread.

## Pull request process

1. Create a feature branch from `main`.
2. Make a focused change — keep PRs small and single-purpose.
3. Add or update tests when your change affects behavior.
4. Run `pytest` and make sure all tests pass.
5. Open a pull request with a clear description of:
   - What the change does.
   - Why it is needed.
   - How it was tested.

## Code style

- Follow PEP 8.
- Use type hints for function signatures.
- Keep functions small and focused.
- Write docstrings for public modules, classes, and functions (one-line summaries are fine).
- Default to no comments — let the code speak for itself. Add a comment only when the *why* is non-obvious.

## Quality and safety

This project creates conversational data, so quality and safety are first-class concerns:

- Never include real personal data, API keys, or secrets in commits.
- Generated datasets should be stored outside the main Git history.
- Validation and privacy checks are the default — do not disable them in PRs without a strong justification.
- If you are adding prompt templates, make sure they do not encourage harmful, deceptive, or privacy-invasive outputs.

## Community

- Be respectful and constructive in discussions.
- Use GitHub Issues for bug reports and feature requests.
- If you are unsure about a change, open an issue to discuss before writing code.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
