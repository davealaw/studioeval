# StudioEval

**StudioEval** is a comprehensive, lightweight evaluation framework for benchmarking Large Language Models (LLMs), with [LM Studio](https://lmstudio.ai) as the default inference backend. It also supports explicitly named models on OpenAI-compatible text Chat Completions servers. The native LM Studio integration supports local GGUF models and MLX, llama.cpp, and other inference engines through LM Studio's unified API.

> **Inspired by [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)**: StudioEval was created to address lm-eval's limitations with GGUF file handling and lack of MLX support. While it shares a subset of the Hugging Face datasets that lm-eval uses, StudioEval focuses specifically on local inference through LM Studio and implements only a subset of lm-eval's testing features, optimized for this use case.

## ✨ Key Features

- **🏗️ Clean Architecture**: Refactored with separation of concerns - orchestrator, model manager, dataset registry
- **📊 Multiple Evaluation Types**: Supports MCQ, math reasoning, grammar checking, and custom evaluations
- **🔧 Flexible Configuration**: JSON-based dataset configurations with per-dataset parameter overrides
- **🎯 Smart Parameter Precedence**: CLI args override config files, config files override defaults
- **🛡️ Robust Error Handling**: Graceful handling of missing files, malformed configs, and model errors
- **🧪 Comprehensive Testing**: 100+ tests covering unit, integration, and end-to-end scenarios
- **📈 Rich Reporting**: Detailed accuracy metrics, performance stats, and CSV output
- **🔍 Advanced Model Selection**: Support for glob patterns, architecture filters, and model sets

## ⚠️ Current Limitations

**StudioEval currently supports a focused subset of evaluation types:**

- **📝 Exact Answer Matching**: Questions with single, precise answers (e.g., math problems, factual queries)
- **🎯 Multiple Choice Questions**: MCQ datasets with A/B/C/D answer options
- **🚫 Not Supported**: Open-ended generation tasks, complex reasoning chains, subjective evaluations, or tasks requiring human judgment

This design choice ensures reliable, automated scoring while maintaining compatibility with LM Studio's inference capabilities. Future versions may expand to include additional evaluation paradigms.

## 🏗️ Architecture

StudioEval follows a modular, testable architecture:

```
studioeval/
├── studioeval.py             # CLI entry point
├── core/                     # Core business logic
│   ├── evaluator.py          # Main orchestration
│   ├── model_manager.py      # Model lifecycle management
│   └── dataset_registry.py   # Dataset loading and evaluation
├── interfaces/               # Abstract interfaces
│   └── model_client.py       # Model client interface
├── implementations/          # Concrete implementations
│   ├── lmstudio_client.py    # LM Studio API client
│   └── mock_client.py        # Testing mock client
├── eval_datasets/            # Dataset loaders
│   ├── custom/               # Custom evaluation datasets
│   │   ├── grammar.py
│   │   ├── math.py
│   │   └── custom_mcq.py
│   ├── huggingface/          # Hugging Face datasets
│   │   ├── arc.py
│   │   ├── gsm8k.py
│   │   ├── mmlu.py
│   │   ├── commonsense_qa.py
│   │   ├── logiqa.py
│   │   └── truthfulqa.py
│   └── default_evals.py      # Default evaluation configurations
├── utils/                    # Utility functions
│   ├── text_parsing.py       # Text parsing and extraction
│   ├── params.py             # Parameter merging logic
│   ├── timing_utils.py       # Duration formatting
│   └── data_loading.py       # Data loading helpers
├── config/                   # Configuration management
├── models/                   # Model metadata and loading
├── examples/                 # Example configurations
├── tests/                    # Comprehensive test suite
└── README.md
```

## 🚀 Quick Start

### 1. Installation

```bash
git clone <repository-url>
cd StudioEval
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Activate `.venv` in each new terminal before running StudioEval. Run tests with
`python -m pytest` so the application and tests use the same Python 3.14 environment.

### 2. Start LM Studio

1. Install and launch [LM Studio](https://lmstudio.ai)
2. Load your desired models
3. Start the local server (default: http://localhost:1234)

### 3. Basic Usage

```bash
# Evaluate a specific model
python studioeval.py --model "your-model-name"

# Evaluate all loaded models
python studioeval.py --all

# Use a custom dataset configuration
python studioeval.py --model "your-model" --datasets-config examples/run_base_benchmarks.json

# Filter models by pattern
python studioeval.py --model-filter "llama*" --sample-size 50
```

## 📋 Supported Datasets

### 🤗 Hugging Face Datasets
- **ARC** (AI2 Reasoning Challenge) - Science reasoning (Default tinyArc)
- **GSM8K** - Grade school math word problems   (Default tinyGSM8K)
- **MMLU** (Massive Multitask Language Understanding) - Knowledge across 57 subjects (Default tinyMMLU)
- **TruthfulQA** - Truthfulness evaluation - Single Answer (Default tinyTruthfulQA)
- **WinoGrande** - Winograd Schema Challenge  - Fill-in-a-blank task with binary options (Default tinyWinoGrande)
- **HellaSwag** - Commonsense sentence completion (Default tinyHellaswag)
- **CommonSenseQA** - Commonsense reasoning
- **LogiQA** - Logical reasoning

### 🎯 Custom Datasets
- **Grammar** - Minimal-edit grammar correction with one or more accepted answers per sentence (100 Questions); see below
- **Math** - Separate Elementary and high school mathematics (Exact numeric answer - 100 Questions each)
- **Custom MCQ** - Multiple choice questions for various domains - Proof of Concept Examples
  - ***Creative Writing*** - Writing Mechanics and editing (120 Questions)
  - ***Coding*** - Realistic high technical cross topics (110 Questions)
  - ***Data Analysis*** - Comprehensive data analysis topics (135 Questions)

#### ✏️ Grammar

Each sentence is corrected with a minimal-edit prompt: fix errors only, don't
rephrase, and return correct sentences unchanged.

- Items list every accepted correction (`"answers": [...]`). A single
  `"answer"` string also works for simple custom datasets.
- Answer extraction takes the final "Corrected:" sentence and ignores reasoning
  blocks (including LM Studio's inline reasoning) and trailing explanations.
- Matching ignores wrapping quotes or markdown, contractions, extra spaces and
  a missing final period. Other punctuation still counts.

Grammar scores from before 0.10.0 used an older dataset and stricter
single-answer scoring, and are not comparable with current scores. To
reproduce one, check out the `v0.9.0` release.

#### 📝 Adding Your Own Custom MCQ Dataset

StudioEval supports custom Multiple Choice Question (MCQ) datasets in JSONL format. You can easily drop in your own dataset by following the required format and configuration steps.

**Required JSONL Format:**
Each line in your `.jsonl` file must be a valid JSON object with these required fields:

```json
{"id": "q_001", "question": "Your question text here?", "choices": {"A": "First option", "B": "Second option", "C": "Third option", "D": "Fourth option"}, "answer": "B", "difficulty": "medium"}
```

**Required Fields:**
- `id`: Unique identifier for the question (string)
- `question`: The question text (string)
- `choices`: Object with exactly 4 options labeled "A", "B", "C", "D" (object)
- `answer`: The correct answer letter - must be one of "A", "B", "C", or "D" (string)
- `difficulty`: Question difficulty level - "easy", "medium", or "hard" (string)

**Setup Steps:**
1. Create your JSONL file following the format above
2. Place it in `eval_datasets/custom/data/`
3. Add configuration to your dataset config JSON:

```json
{
  "eval_type": "custom_mcq",
  "dataset_path": "eval_datasets/custom/data/your_dataset.jsonl", 
  "dataset_name": "your_dataset_name",
  "sample_size": null
}
```

**Example Usage:**
```bash
# Evaluate using your custom MCQ dataset
python studioeval.py --model "your-model" --datasets-config your_custom_config.json
```

## ⚙️ Configuration

### Dataset Configuration

Create JSON files to specify which datasets to run:

```json
[
  {
    "eval_type": "mmlu",
    "dataset_path": "tinyBenchmarks/tinyMMLU",
    "dataset_name": "tinyMMLU",
    "split": null,
    "seed": 42,
    "sample_size": 100
  },
  {
    "eval_type": "gsm8k",
    "dataset_path": "tinyBenchmarks/tinyGSM8k",
    "dataset_name": "tinyGSM8k",
    "sample_size": null  # Uses CLI default
  }
]
```

### Communication Configuration

Configure LM Studio communication parameters:

```json
{
  "timeout": 600,
  "GENERATION_PARAMS": {
    "temperature": 0.0,
    "topPSampling": 1.0,
    "topKSampling": 1,
    "repeatPenalty": 1.00,
    "maxTokens": 8192
  }
}
```

`maxTokens` is a ceiling, not a target: models stop when they finish. The
default of 8192 leaves room for reasoning models, which use much of their
output on thinking before the answer. An answer cut off at the limit is scored
as incorrect, and each benchmark warns how many answers were cut off; raise
`maxTokens` if a model hits it often. A model that loops until the limit makes
that question take longer. `timeout` applies only to the OpenAI-compatible
backend (see below).

The defaults use greedy decoding (`temperature: 0.0`, `topKSampling: 1`).
Splash (YUZU) requires an integer top-k from 1 to 32 and does not support
`0` to disable top-k filtering. At temperature zero, changing top-k from
disabled to 1 should preserve greedy token selection.

Existing files passed with `--comm-config` override these defaults: change any
explicit `topKSampling: 0` to `1` when using Splash. To enable sampling, set a
positive temperature and a top-k greater than 1 supported by the backend.

LM Studio Python SDK 1.5.0 also rejects `format: "yuzu"` in model metadata,
including metadata returned after a successful generation. StudioEval adds
`yuzu` to the SDK's accepted formats at startup, preserving validation of other
fields and formats. This temporary compatibility fix uses an internal SDK type
and can be removed once the SDK supports YUZU natively. Restart StudioEval after
updating; no edits to installed SDK files are needed.

## 🎛️ Command Line Options

### Model Selection
```bash
--model MODEL                 # Specific model ID
--model-filter PATTERN        # Glob pattern (e.g., 'llama*', '*7B*')
--model-arch ARCH            # Architecture filter (e.g., 'qwen*')
--model-set FILE             # File with model IDs (one per line)
--all                        # Evaluate all loaded models
```

### Evaluation Control
```bash
--datasets-config FILE       # Custom dataset configuration
--sample-size N              # Samples per dataset (0 = all)
--seed N                     # Random seed for reproducibility
```

### Output & Logging
```bash
--log-level LEVEL            # DEBUG, INFO, WARNING, ERROR
--log-file FILE              # Log to file instead of console
--save-details               # Save per-question records to results/details/
--raw-duration               # Output seconds instead of human-readable time
```

### Configuration
```bash
--comm-config FILE           # LM Studio communication settings
```

## 📊 Output & Results

StudioEval provides detailed evaluation results:

```
--- Evaluating llama-3-8b ---
✅ tinyMMLU accuracy: 65.2% (326/500)
📊 tinyMMLU average response tokens/sec: 42.5

✅ tinyGSM8k accuracy: 73.8% (369/500) 
📊 tinyGSM8k average response tokens/sec: 38.2

📊 Took 4m 23.45s to evaluate llama-3-8b
📊 Overall accuracy: 69.5%
📊 Overall average response tokens per second: 40.35
📄 Results saved to evaluation_summary.csv
```

### Per-question details (`--save-details`)

To see why a model scored the way it did, run with `--save-details`. Every
benchmark then writes one JSON line per question to
`results/details/<dataset>/<model>-<timestamp>-<id>.jsonl` with: `index`,
`id` (when the dataset has one), `question`, the full `prompt` (including
choices in the order shown), `expected`, `raw_output`, `extracted`, `correct`,
`stop_reason` and `completion_tokens`. Saved records can be compared item by
item across runs, or rescored later if answer parsing changes. Normal runs
write nothing.

Every benchmark also warns when answers were cut off at the token limit or
lost to request errors; those answers are scored as incorrect.

### CSV Output

StudioEval generates two types of CSV reports:

#### Dataset Results (`evaluation_summary.csv`)
Per-dataset results for every model in the most recent run:

| model | dataset | correct | total | skipped | accuracy | tok_per_sec |
|-------|---------|---------|-------|---------|----------|-------------|
| llama-3-8b | tinyMMLU | 326 | 500 | 0 | 65.2 | 42.5 |
| llama-3-8b | tinyGSM8k | 369 | 500 | 0 | 73.8 | 38.2 |

#### Model Accuracy Summary (`model_accuracy_summary.csv`)
Comparative summary across all evaluated models with dynamic columns:

| model | commonsenseqa | grammar | tinyMMLU | overall | time | tokens |
|-------|---------------|---------|----------|---------|------|---------|
| llama-3-8b | 85.0 | 82.0 | 65.2 | 77.4 | 4m 23s | 40.35 |
| mistral-7b | 83.5 | 84.0 | 70.1 | 79.2 | 3m 15s | 45.2 |

The model summary CSV:
- Updates automatically after each model evaluation
- Includes dynamic columns for all datasets evaluated across any model
- Preserves historical results across multiple evaluation runs
- Handles models evaluated on different dataset subsets: re-running a model on
  some datasets replaces only those scores, and `overall` covers every dataset
  in the row, weighted by its number of questions
- Ends with a `counts` column (`{"dataset": [correct, total], ...}`) used to
  compute `overall`; rows written before 0.11.0 have none until re-run

A native run exits with status 1 if any dataset fails, after evaluating the
rest.

## OpenAI-compatible servers

Run from the repository root with your server already running. For example, with
Ollama serving `gpt-oss:20b`:

```bash
source .venv/bin/activate
python studioeval.py \
  --backend openai-compatible \
  --base-url http://localhost:11434/v1 \
  --model gpt-oss:20b \
  --datasets-config examples/run_openai_smoke.json
```

This runs two existing multiple-choice questions. Replace the URL and model ID
for another compatible server, including oMLX or Unsloth when its configured
endpoint exposes text Chat Completions. These servers use the same generic
client; only Ollama has been live-tested so far. The API root must include any
required path prefix, such as `/v1`; StudioEval appends `/chat/completions`.

Use `--model-set FILE` instead of `--model` for an explicit batch. No model
discovery, health probe, load, or unload requests are sent. The server manages
models. `--all`, `--model-filter`, and `--model-arch` remain LM Studio features.
Existing commands without `--backend` still use the native LM Studio SDK.

For authentication, set an environment variable in your shell and pass its name
with `--api-key-env BENCHMARK_API_KEY`. Without that option, no bearer token is
sent. Tokens are not included in the run record, and credentials in URLs are
rejected.

Without a communication file, compatible mode now sends the portable native
benchmark defaults: `temperature: 0.0`, `top_p: 1.0`, and `max_tokens: 8192`.
These values come from the native default configuration; native behavior is
unchanged. A communication file's `OPENAI_GENERATION_PARAMS` merges over these
defaults, so overriding only the token budget keeps the sampling settings.
The legacy `GENERATION_PARAMS` object is not used for compatible overrides.
Use `--comm-config examples/communications_openai.json` as an editable example.

An explicit `max_completion_tokens` replaces the default `max_tokens`; do not
specify both. Set a parameter to JSON `null` to omit it from the request if the
server/model does not support it. To use server defaults for all three fields,
set all three to `null`; an empty object keeps StudioEval's defaults.
Native `topKSampling` and `repeatPenalty` have no direct standard Chat Completions
equivalents and are not translated. Server-specific equivalents can be supplied
explicitly when supported. Matching the portable settings improves comparability
but does not guarantee identical answers across runtimes, quantizations, chat
templates, reasoning modes, or token-budget implementations.
Invalid generic configuration fails rather than silently falling back.
The dataset `--seed` controls sampling, not model-generation determinism.

The default connection/read timeout is 600 seconds **per request**, with no
overall benchmark time limit. Requests uses a read-inactivity timeout, not a
total request deadline. Because this backend requests non-streaming answers, a
server may send nothing while a model generates a long response. A two-sample
run can succeed while a longer run encounters a slow question.
A slow model generating a long answer can still exceed it: at 8192 tokens,
600 seconds needs about 14 tokens per second. To allow 1200 seconds instead,
pass a JSON file containing `{"timeout": 1200}` with
`--comm-config`, or change `timeout` in your existing file. A timeout-only file
keeps the default generation settings above. Increasing this setting cannot fix a server crash,
disconnection, or a timeout enforced by the server itself. Check the serving
application's logs if failures persist. Failed runs do not resume automatically.

Accuracy uses the same prompts and answer parsers as the native integration.
Completed responses with empty or null content and `finish_reason: "length"` or
`"stop"` count as unanswered (incorrect) and evaluation continues, just as with
empty native output. Reasoning content is never used as a substitute answer.
If a length-limited response contains answer text, the existing parser scores
that text normally. Incorrect and unparseable answers also count as incorrect.
API failures, malformed responses, unsupported output, and empty responses
without a normal completion reason still fail the affected model, preserve
completed dataset results as partial, and produce a nonzero exit status.
Answers already received for the dataset in progress are discarded; rerun the
model to evaluate that dataset again. Other explicitly listed models still run. Streaming, tool calls, content arrays, and
the Responses API are outside this backend's scope.

The backend differences that remain are:

| Behavior | Native LM Studio | OpenAI-compatible |
| --- | --- | --- |
| Dataset prompts, sampling, parsers, accuracy calculation | Shared evaluators | Same evaluators |
| Completed empty answer, including token-limit exhaustion | Counts as incorrect; continues | Same for `stop`/`length`, including null content |
| Generation settings | Native defaults include `maxTokens: 8192`, temperature 0, top-p 1, top-k 1, repeat penalty 1 | Matching portable defaults: `max_tokens: 8192`, temperature 0, top-p 1; explicit overrides supported |
| Request timeout | SDK behavior; the legacy config's `timeout` is not passed to `model.respond` | Explicit HTTP connection/read timeout, default 600 seconds |
| Transport/server errors | Existing adapter logs caught SDK/OS errors and returns an empty answer | Stops the affected model; records failure rather than scoring an outage |
| Dataset errors or no scored questions | Legacy handling may omit a failed dataset and continue | Fails the affected model to prevent an incomplete overall score |
| Unsupported response forms | SDK response handling | Tool/function calls and content arrays fail; empty filtered or unexplained responses fail |
| Model selection and lifecycle | Discovery, filtering, loading, unloading | Explicit IDs; server manages loading and unloading |
| Speed | SDK measurement | `N/A`; no comparable standard generation-speed measurement |
| Reports | Existing files and model-summary updates | Separate run directories; failed models excluded from the completed summary |

These failure-policy differences preserve the existing native behavior while
making generic infrastructure failures explicit. A token-limit completion is a
scoring outcome, not an infrastructure failure.

Results are written under `results/openai-compatible/<host>-<port>-<path>`,
relative to the current directory, so each endpoint gets its own folder; the
example above uses `results/openai-compatible/localhost-11434-v1`. Pass
`--output-dir PATH` to choose another location, for example to group an
experiment. A chosen directory must be empty on first use; OS metadata files
(`.DS_Store`, `Thumbs.db`, `desktop.ini`) and `.gitkeep` are ignored. Each output
directory is bound to the endpoint that first used it, and each invocation
creates a unique subdirectory containing:

- `run.json`: requested configuration, model IDs, run status, and failures.
- `model-0.csv`, `model-1.csv`, etc.: completed dataset results for each model
  (created only once a dataset completes).
- `model_accuracy_summary.csv`: only fully completed models from that run.

Older runs and existing native LM Studio reports are preserved. Generic tokens/sec
is `N/A` in logs and blank in CSVs; missing token usage never prevents scoring.
Elapsed time is reported but is not a generation-throughput measurement. Use
separate experiment directories when changing runtimes or model artifacts at the
same URL; record versions, quantization, context, reasoning, and chat-template
settings when comparing accuracy. The API may not expose or honor every setting.

## 🧪 Testing

StudioEval includes a comprehensive test suite:

CI enforces at least **80% overall line coverage** on the full suite
(`python -m pytest --cov-fail-under=80`). Coverage is reported on every run, but
running a single file or test does not fail on the overall floor.

```bash
# From the repository root, activate the project environment
source .venv/bin/activate

# Run all tests
python -m pytest

# Run specific test categories  
python -m pytest -m unit           # Unit tests only
python -m pytest -m integration    # Integration tests only
python -m pytest -m e2e            # End-to-end tests only

# Run with coverage
python -m pytest --cov --cov-report=html
```

If collection fails with `ModuleNotFoundError: No module named 'hypothesis'`,
check that `.venv` is activated. A bare `pytest` command may resolve to a global
installation with different dependencies. If the activated environment is missing
test dependencies, install them with `python -m pip install -e '.[dev]'`.

## 🔧 Development

### Adding New Datasets

1. Create a new dataset loader in `eval_datasets/custom/` or `eval_datasets/huggingface/`
2. Implement the required interface methods
3. Add the dataset to `default_evals.py` if desired
4. Write tests for the new dataset

### Extending Model Support

1. Implement the `ModelClient` interface in `implementations/`
2. Update the `ModelManager` to support the new client
3. Add configuration options as needed

### Version Management

```bash
# Check current version
python studioeval.py --version
# or programmatically:
python -c "from __version__ import __version__; print(__version__)"

# Quick version bump (version only)
python scripts/bump_version.py patch   # 0.5.0 → 0.5.1
python scripts/bump_version.py minor   # 0.5.0 → 0.6.0  
python scripts/bump_version.py major   # 0.5.0 → 1.0.0

# Full release (version + changelog)
python scripts/release.py patch        # Updates version + CHANGELOG.md
```

Versioning follows [Semantic Versioning](https://semver.org):
- **Major**: Breaking changes
- **Minor**: New features, backward compatible
- **Patch**: Bug fixes, backward compatible

### Changelog Management

**Manual Process (Recommended)**: Update `CHANGELOG.md` as you develop:

```markdown
## [Unreleased]

### Added
- New dataset support for CustomEval
- Enhanced error handling for timeouts

### Fixed
- Bug in model selection when using glob patterns

### Changed
- Improved performance for large datasets
```

**Release Process**:
1. Update changelog throughout development
2. Use `scripts/release.py` to prepare release (auto-moves `[Unreleased]` to version)
3. Review changes with `git diff`
4. Commit, tag, and push

### Code Quality & Formatting

StudioEval relies on [Ruff](https://docs.astral.sh/ruff/) for both formatting and linting, plus `mypy` for type checking. Before sending a PR:

```bash
# Format the codebase (Black-compatible defaults)
python3 -m ruff format .

# Lint and auto-fix safe issues
python3 -m ruff check --fix .

# Type-check
python3 -m mypy .
```

These commands keep contributions consistent without requiring a separate formatter.

## 🎯 Parameter Precedence

StudioEval uses a clear parameter precedence system:

1. **Explicit CLI arguments** (highest priority)
2. **Dataset configuration values** (medium priority)  
3. **CLI defaults** (lowest priority)

Example:
```bash
# CLI --sample-size 100 overrides everything
python studioeval.py --model "test" --sample-size 100 --datasets-config config.json

# Config values override CLI defaults when CLI not explicit
python studioeval.py --model "test" --datasets-config config.json  # Uses config sample_size
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Write tests for your changes
4. Ensure all tests pass
5. Submit a pull request

## 📜 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- [EleutherAI's lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) for pioneering comprehensive LLM evaluation and inspiring this project
- [LM Studio](https://lmstudio.ai) for providing excellent local LLM inference
- [Hugging Face](https://huggingface.co) for dataset access and tools
- The open source LLM community for inspiration and datasets
