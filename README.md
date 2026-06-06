# Chat Dataset Generation

**A reproducible open-source toolkit for generating, validating, and exporting multi-turn chat datasets for LLM research, evaluation, and fine-tuning.**

`Chat_dataset_generation` is designed to help developers and researchers move from one-off prompting to a more structured dataset-generation workflow. Instead of manually writing isolated conversations, the project focuses on a repeatable pipeline: define a scenario, generate conversations, validate the output, attach metadata, and export the result in a training-friendly format.

This repository is especially useful for small teams, students, and open-source builders who need high-quality conversational data but do not have access to large proprietary annotation pipelines.

---

## Why this project matters

Conversational AI projects often depend on datasets that are expensive to collect, difficult to audit, or not well matched to a specific downstream task. Synthetic chat-data generation can help, but only when it is handled carefully.

This project aims to make chat dataset creation:

- **Reproducible** — prompts, generation settings, and output structure should be easy to inspect and rerun.
- **Configurable** — users should be able to control topics, roles, conversation length, tone, and output format.
- **Auditable** — generated records should include useful metadata so future users know how the data was created.
- **Extensible** — the pipeline should be simple enough for contributors to add new prompt templates, providers, validators, and exporters.
- **Responsible** — generated data should be checked for format quality, duplication, unsafe content, and privacy-sensitive text before it is reused.

---

## Project goals

The long-term goal is to become a lightweight but practical dataset infrastructure project for LLM builders.

The repository focuses on four core problems:

1. **Scenario-driven conversation generation**  
   Generate multi-turn conversations from structured task descriptions, personas, topics, or seed prompts.

2. **Dataset quality control**  
   Add validation steps such as schema checks, turn-count checks, length checks, duplicate detection, and review flags.

3. **Export for downstream ML workflows**  
   Save generated conversations in formats that can be used for fine-tuning, evaluation, benchmarking, or further annotation.

4. **Open-source maintainability**  
   Keep the project simple enough for contributors to understand, test, extend, and reuse.

---

## Intended users

This project is built for:

- LLM application developers who need custom chat examples for testing or fine-tuning.
- Researchers experimenting with synthetic dialogue data.
- Students learning how dataset pipelines work.
- Open-source maintainers building evaluation sets for chat agents.
- Teams that need domain-specific conversation examples but want a transparent generation process.

---

## Key capabilities

The repository is organized around a modular chat-data generation workflow:

- **Prompt-based chat synthesis**  
  Create conversations from task descriptions, topic prompts, role definitions, or scenario templates.

- **Multi-turn dialogue support**  
  Generate conversations with multiple user/assistant turns rather than only single-turn Q&A pairs.

- **Configurable generation parameters**  
  Control the number of examples, conversation length, temperature, topic, style, and output path.

- **Structured output**  
  Export records as JSON or JSONL so they can be consumed by common LLM training and evaluation tools.

- **Metadata-aware dataset records**  
  Preserve information such as prompt source, generation settings, timestamp, model/provider name, and validation status.

- **Quality-control hooks**  
  Support checks for missing fields, malformed records, repeated conversations, empty responses, unsafe content, and overly short or overly long turns.

- **Provider-friendly design**  
  The project can be adapted to OpenAI-compatible APIs, local models, or other model providers through a thin generation interface.

---

## High-level workflow

```mermaid
flowchart LR
    A[Scenario / Seed Prompt] --> B[Prompt Template]
    B --> C[LLM Generation]
    C --> D[Conversation Parser]
    D --> E[Validation & Filtering]
    E --> F[Metadata Attachment]
    F --> G[JSON / JSONL Export]
    G --> H[Fine-tuning, Evaluation, or Review]
```

The important idea is that data generation should not end at “call a model and save text.” A useful dataset pipeline also needs structure, validation, metadata, and reproducible configuration.

---

## Example dataset record

A generated conversation should be stored in a consistent schema. One recommended format is:

```json
{
  "id": "chat_000001",
  "source": "synthetic",
  "scenario": "student asks for help understanding recursion",
  "language": "en",
  "messages": [
    {
      "role": "user",
      "content": "I keep hearing that recursion is a function calling itself. Why is that useful?"
    },
    {
      "role": "assistant",
      "content": "Recursion is useful when a problem can be broken into smaller versions of the same problem, such as walking through a folder tree or computing factorials."
    },
    {
      "role": "user",
      "content": "So does recursion always need a stopping condition?"
    },
    {
      "role": "assistant",
      "content": "Yes. The stopping condition is called the base case. Without it, the function would keep calling itself until the program runs out of stack space."
    }
  ],
  "metadata": {
    "generator": "openai-compatible-model",
    "temperature": 0.7,
    "turns": 4,
    "validated": true,
    "created_at": "2026-06-06T00:00:00Z"
  }
}
```

This structure keeps the dataset easy to inspect and easy to adapt for fine-tuning or evaluation.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/neutronstar238/Chat_dataset_generation.git
cd Chat_dataset_generation
```

Create and activate a virtual environment:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If the repository is still in early development and `requirements.txt` is not complete yet, pin the dependencies used by the current scripts before publishing a release. Reproducible dependency management is important for dataset work.

---

## Configuration

For API-based generation, store secrets in environment variables rather than hard-coding them in source files.

Example:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

A typical configuration may include:

```yaml
generation:
  provider: openai-compatible
  model: gpt-4.1-mini
  temperature: 0.7
  max_conversations: 100
  max_turns: 6

dataset:
  language: en
  output_format: jsonl
  output_path: outputs/chat_dataset.jsonl

quality:
  min_turns: 2
  max_turns: 8
  remove_duplicates: true
  require_non_empty_messages: true
  attach_metadata: true
```

---

## Usage

A recommended command-line workflow is:

```bash
python generate_dataset.py \
  --config configs/example.yaml \
  --output outputs/chat_dataset.jsonl
```

If your local entry-point script has a different name, keep the command in this README aligned with the actual repository code before submitting or tagging a release.

After generation, inspect the output:

```bash
head -n 3 outputs/chat_dataset.jsonl
```

Run validation:

```bash
python validate_dataset.py \
  --input outputs/chat_dataset.jsonl
```

Recommended validation checks:

- Every record has an `id`.
- Every record has a non-empty `messages` list.
- Every message has a valid `role`.
- Every message has non-empty `content`.
- The number of turns is within the configured range.
- Duplicated conversations are removed or flagged.
- Metadata is attached for traceability.

---

## Suggested repository structure

A clean structure for this project is:

```text
Chat_dataset_generation/
├── configs/
│   └── example.yaml
├── prompts/
│   └── examples.md
├── outputs/
│   └── .gitkeep
├── src/
│   ├── generator.py
│   ├── validators.py
│   ├── exporters.py
│   └── schema.py
├── tests/
│   ├── test_schema.py
│   └── test_validation.py
├── generate_dataset.py
├── validate_dataset.py
├── requirements.txt
├── LICENSE
└── README.md
```

The exact layout can evolve, but contributors should be able to quickly find:

- where prompts are defined,
- where generation happens,
- where validation happens,
- where output formats are implemented,
- and where tests are located.

---

## Quality and safety principles

Because this project creates conversational data, quality and safety should be treated as first-class engineering concerns.

Recommended safeguards:

1. **No private data by default**  
   The project should not require real user conversations or private messages to generate examples.

2. **Metadata transparency**  
   Generated data should record the generation method and configuration whenever possible.

3. **Human review for sensitive domains**  
   Datasets intended for education, medicine, law, finance, or safety-critical use should go through human review before use.

4. **Deduplication and format checks**  
   Low-quality repeated samples can harm downstream training or evaluation.

5. **Separation of generated data and source code**  
   Large generated datasets should usually be stored outside the main Git history or released separately.

6. **Clear usage boundaries**  
   This project should not be used to generate deceptive, abusive, privacy-invasive, or harmful datasets.

---

## Evaluation ideas

To make the project more useful to the open-source community, generated datasets can be evaluated using both automatic and human-readable checks.

Recommended metrics:

| Category | Example check |
| --- | --- |
| Schema quality | Percentage of valid JSON/JSONL records |
| Dialogue completeness | Average turns per conversation |
| Diversity | Unique topics, intents, and opening prompts |
| Duplication | Exact and near-duplicate rate |
| Safety | Number of records flagged for review |
| Utility | Performance of a model or agent evaluated on the generated set |
| Reproducibility | Whether a run can be reproduced from config and seed |

A strong dataset pipeline should make these checks easy to run and easy to report.

---

## Roadmap

Planned improvements:

- [ ] Add a stable CLI interface for generation and validation.
- [ ] Add example prompt templates for education, coding help, customer support, and general assistant conversations.
- [ ] Add JSON Schema validation for dataset records.
- [ ] Add automatic duplicate detection.
- [ ] Add safety and privacy review flags.
- [ ] Add unit tests for validators and exporters.
- [ ] Add GitHub Actions for linting and tests.
- [ ] Add example datasets or small demo outputs.
- [ ] Add documentation for using generated data in fine-tuning or evaluation workflows.
- [ ] Add support for multiple model providers.

---

## How Codex-style automation can help this project

This repository is a good fit for coding-agent assistance because many maintenance tasks are repetitive but important:

- writing and updating validation tests,
- refactoring dataset schemas,
- adding exporters for new formats,
- improving prompt-template organization,
- reviewing pull requests for data-quality regressions,
- generating small reproducible examples,
- maintaining documentation,
- and checking that new contributors do not break the generation pipeline.

The project benefits from tools that can reduce maintenance load while preserving code quality and review discipline.

---

## Contributing

Contributions are welcome.

Good first contributions include:

- adding prompt templates,
- improving validation checks,
- adding unit tests,
- documenting example workflows,
- adding small demo datasets,
- improving error messages,
- adding exporters for common formats,
- and improving the README.

Suggested workflow:

1. Fork the repository.
2. Create a feature branch.
3. Make a focused change.
4. Add or update tests when possible.
5. Open a pull request explaining the motivation and behavior change.

Please keep generated secrets, API keys, and private data out of commits.

---

## Maintainer notes

For open-source sustainability, this project should prioritize:

- clear examples,
- stable commands,
- small reproducible tests,
- low setup friction,
- responsible dataset generation,
- and transparent documentation.

These are the areas most likely to help new users trust and reuse the project.

---

## License

Add a `LICENSE` file before making a formal release or submitting the repository for open-source programs.

Recommended options:

- **MIT License** for a simple permissive license.
- **Apache-2.0 License** if explicit patent grants are important.

After choosing a license, update this section to match the actual license used by the repository.

---

## Citation

If this project helps your research, coursework, or open-source work, consider citing or linking back to the repository:

```text
Chat Dataset Generation
https://github.com/neutronstar238/Chat_dataset_generation
```

---

## Contact

Maintainer: [neutronstar238](https://github.com/neutronstar238)

For bugs, feature requests, and discussion, please use GitHub Issues.
