# Changelog

All notable changes to StudioEval will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.1] - 2026-12-29

### Fixed

- Routine Hugging Face requests logged by `httpx2` no longer appear at the
  default INFO level. Warnings and errors remain visible. Use
  `--log-level DEBUG` to see individual requests.

## [0.11.0] - 2026-12-08

### Added

- `--save-details` now writes per-question records for every benchmark, not
  just grammar, in one shared format that includes the full prompt.
- Every benchmark warns when answers were cut off at the token limit or lost
  to request errors (`utils/stop_reasons.py`), as grammar already did.

### Changed

- **Score-changing:** the default token limit rises from 2000 to 8192
  (`maxTokens` native, `max_tokens` compatible), so reasoning models are no
  longer cut off mid-thought and scored incorrect. Models that finish early
  are unaffected; a model that loops until the limit takes longer per question.
  A `--comm-config` file that sets the limit still overrides it.
- The default OpenAI-compatible request timeout rises from 180 to 600 seconds
  so long answers from slower models do not time out. Native LM Studio runs
  do not use `timeout`.

### Removed

- Per-question debug log lines (expected/predicted, incorrect answers, and
  repeated prompts), which the `--save-details` records replace.

### Fixed

- **Score-changing:** `hs_math` question `q_53` had the wrong answer key
  (4.574); the correctly rounded value is 4.575, so models that answered it
  correctly were marked wrong.
- **Score-changing:** math, multiple-choice and ARC scores may rise compared
  with earlier releases, because answers that were previously misread are now
  scored correctly.
  - Numeric answers (math, GSM8K) use the number after the *last* `Answer:`,
    tolerate markdown (`**Answer:**`), currency symbols and thousands
    separators (`1,250`), and fall back to the last number rather than the
    first.
  - Multiple-choice letters only count when they stand alone, so letters
    inside words ("correct") or the article "a" are no longer read as
    answers.
  - Reasoning from thinking models, including LM Studio's inline reasoning
    separator, is removed before numeric and multiple-choice answers are
    extracted.
  - ARC items whose choices are labelled 1-4 are shown and scored as A-D, and
    items with 3 or 5 choices list the matching letters in the prompt.
- `evaluation_summary.csv` keeps every model of a run, with a `model` column,
  instead of only the last model's results.
- Native runs return a failure exit status when any dataset fails; remaining
  datasets and models are still evaluated.
- Re-running a model on some datasets keeps its other scores in
  `model_accuracy_summary.csv`, and `overall` is recomputed across all of
  them, weighted by question count, using a new trailing `counts` column.
  `counts` is now a reserved dataset name, like `model`, `overall`, `time`
  and `tokens`.
- Unloading a model after its evaluation unloads only that model (matched by
  instance identifier or model key), not whichever model LM Studio considers
  active, and never loads a model just to unload it.
- `SYSTEM_PROMPT` in a native `--comm-config` file is now used instead of
  being silently dropped; unknown top-level keys log a warning; booleans are
  no longer accepted as numbers, and fractional timeouts are kept.
- Options given as `--sample-size=5` or abbreviated (`--sample 5`) now count as
  explicitly set, so they take priority over dataset config values.
- Corrected the `merge_eval_kwargs` docstring: without explicit-argument
  information, config values take priority over CLI values.

## [0.10.0] - 2026-12-08

### Changed

- **Breaking:** the `grammar` benchmark has a revised dataset and scoring.
  Scores are not comparable with earlier releases; use v0.9.0 to reproduce an
  old grammar score.
  - A minimal-edit prompt: fix errors only, don't rephrase, and return correct
    sentences unchanged.
  - Several accepted answers per item (`"answers": [...]`); a single `"answer"`
    string is still accepted.
  - Wrong or contradictory items fixed, and style-only items replaced with
    clear single-fix or already-correct sentences.
  - Answer extraction ignores reasoning blocks, LM Studio's inline reasoning
    and trailing explanations; matching ignores wrapping quotes or markdown,
    contractions, extra spaces and a missing final period.

### Added

- A `--save-details` option that saves per-question grammar records to
  `results/details/` (`utils/details_writer.py`, reusable by other
  benchmarks). Nothing is written without it.
- A grammar warning counting answers cut off at the token limit or lost to
  request errors.

### Removed

- The old grammar scoring helpers `extract_corrected_text` and `is_accepted`
  (with its loose word-swap rules) from `utils.text_parsing`.

## [0.9.0] - 2026-12-07

### Added

- An opt-in OpenAI-compatible text Chat Completions backend
  (`--backend openai-compatible`) with explicit model selection, optional
  bearer authentication, and a separate `OPENAI_GENERATION_PARAMS` block.
  Defaults (temperature 0, top-p 1, 2,000-token cap) derive from the native
  benchmark defaults; partial overrides keep unspecified defaults,
  `max_completion_tokens` replaces `max_tokens`, and explicit null omits a field.
- Isolated per-run reports and explicit API-failure status for generic runs,
  written by default to a per-endpoint folder under `results/openai-compatible/`
  (`--output-dir` overrides it).
  Completed empty or null answers count as incorrect; transport and protocol
  errors fail the affected model rather than being scored. Timeouts, connection
  timeouts and connection errors are reported separately.
- Generic speed is reported as `N/A` (blank in CSVs); missing measurements no
  longer count as zero in averages.
- Strict generic config validation: unknown top-level keys, or a native-only
  `GENERATION_PARAMS` file, are rejected. A timeout-only 600-second example.
- Native LM Studio regression tests, evaluator-routing checks, HTTP integration
  tests, and an enforced 80% overall coverage floor.

### Compatibility

- LM Studio remains the default native SDK backend, with its existing selection,
  model lifecycle, generation defaults, scoring, and CSV behavior preserved.

## [0.8.4] - 2026-09-23

### Fixed

- Changed the default and example `topKSampling` from 0 to 1 to avoid Splash (YUZU) rejecting the disabled sentinel. Temperature remains 0.0 for greedy benchmarking; existing communication configs must update any explicit top-k of 0 to use Splash.
- Added startup compatibility for YUZU model metadata in LM Studio Python SDK 1.5.0, fixing `Invalid enum value 'yuzu'` during model discovery and response decoding without disabling metadata validation.

## [0.8.3] - 2026-09-08

### Changed
- Standardized local development on Python 3.14 with `.python-version`, project-local virtual environment instructions, and Python 3.14 CI coverage.
- Updated dependency requirements to Datasets 5.0.1+, Hugging Face Hub 1.29.0+ (below 2.0), and LM Studio 1.5.0+. Validated with Python 3.14.6 and Hugging Face Hub 1.30.0.
- Test commands and mypy now use the active Python environment rather than a separately selected interpreter or a fixed Python 3.10 type-checking target.

### Fixed
- Declared the required LM Studio client dependency and included the CLI, version module, and nested dataset evaluator packages in installations.
- Suppressed routine HTTPX request logs at the default INFO level while preserving warnings, errors, and full diagnostics with `--log-level DEBUG`. Dataset downloads and online update checks remain enabled.

### Validation
- Python 3.14 test suite, Ruff checks, and mypy passed; ARC and LogiQA downloaded and loaded successfully from a fresh cache with HTTP diagnostics enabled.

## [0.8.2] - 2025-11-12

### Added
- `.pre-commit-config.yaml` enforcing `ruff-format`, `ruff --fix`, `mypy`, and `pytest` so code-quality checks run automatically before every commit.

### Changed
- Codebase updated to satisfy the new Ruff formatting/lint rules and mypy typing checks, touching CLI glue (`studioeval.py`, `__init__.py`) and supporting tests.
- Unit tests now patch the CLI module directly, keeping mocking stable after the package rename and ensuring lint/type tooling passes.

## [0.8.1] - 2025-11-11

### Changed
- `utils/text_parsing.py`: `extract_mcq_letter` now trims LM Studio control tokens, prefers the last explicit `Answer:` marker, and tolerates lightweight punctuation around the choice, while `extract_corrected_text` strips sentinel tags, XML fragments, and fenced blocks to return only the corrected sentence.
- `eval_datasets/custom/grammar.py`: The grammar evaluator now routes responses through the shared parsing utilities, logs normalized comparisons, and scores with the tolerant `is_accepted` matcher to reduce false negatives for stylistic equivalents.

## [0.8.0] - 2025-01-21

### Added
- **Model Accuracy Summary CSV (`model_accuracy_summary.csv`)**:
  - Comparative summary report across all evaluated models with dynamic columns
  - Automatically generated/updated after each model evaluation  
  - One row per model with accuracy results for each dataset evaluated
  - Includes overall accuracy, execution time, and average tokens per second
  - Handles models evaluated on different dataset subsets gracefully
  - Preserves historical results across multiple evaluation runs
  - Dynamic column generation based on datasets encountered across all models
- **Enhanced Reporting Workflow**: Users now get both detailed per-dataset results (`evaluation_summary.csv`) and comparative model summaries (`model_accuracy_summary.csv`)
- **Comprehensive Unit Tests**: Full test coverage for model accuracy summary functionality with 6 test methods
- **Demo Script**: Added `examples/demo_model_summary.py` to demonstrate the new feature
- **Documentation Updates**: Updated README.md with model accuracy summary format and usage examples

### Changed
- **Improved CSV Output**: StudioEval now generates two complementary CSV reports for better analysis workflows
- **Enhanced Model Comparison**: Easy comparison of model performance across different datasets

## [0.7.0] - 2025-09-20

### Added
- **Comprehensive Unit Tests for HellaSwag Evaluator**:
  - Basic evaluation functionality with correct/incorrect model responses  
  - Mixed results handling (partial correct answers)
  - Malformed dataset item detection and skipping (empty context, insufficient endings, invalid labels)
  - Prompt formatting verification
  - Unparseable model response handling
  - Custom parameter passing validation
  - Empty dataset handling
  - Integer and string label format support
  - 9 comprehensive test methods covering all edge cases
- **Comprehensive Unit Tests for WinoGrande Evaluator**:
  - Basic evaluation functionality with binary choice format
  - Wrong answers and mixed results handling
  - Malformed dataset item detection and skipping (empty fields, missing data, invalid answers)
  - Answer format handling for different formats ("1"/"2", "A"/"B", "a"/"b")
  - Prompt formatting verification
  - Unparseable model response handling
  - Custom parameter passing validation
  - Empty dataset handling
  - Binary choice extraction using `extract_mcq_letter`
  - 10 comprehensive test methods covering all edge cases
- **Enhanced Test Coverage**: Both HellaSwag and WinoGrande evaluators now have comprehensive test coverage
- **Test Suite Expansion**: Added 19 new comprehensive test methods across both evaluators

### Fixed
- **Integration Test Compatibility**: Verified all config error handling integration tests work correctly with new fail-fast orchestrator behavior
- **Test Framework Robustness**: All 392 tests now pass consistently with 82% overall test coverage
- **Evaluator Test Coverage Gap**: Filled missing test coverage for HellaSwag and WinoGrande evaluators

### Changed
- **Improved Test Reliability**: All HellaSwag and WinoGrande tests now pass consistently
- **Enhanced Error Handling Testing**: Comprehensive coverage of malformed data, network issues, and parsing failures
- **Test Pattern Consistency**: New tests follow established patterns and conventions from existing evaluator tests

## [0.6.0] - 2025-08-11

### Added
- **Comprehensive Unit Tests for CommonsenseQA Evaluator**:
  - Basic evaluation functionality with correct/incorrect model responses
  - Mixed results handling (partial correct answers)
  - Malformed dataset item detection and skipping
  - Unparseable model response handling
  - Custom parameter passing validation
  - Empty dataset handling
  - Prompt formatting verification
  - Extract letterToE (A-E) support validation
- **Comprehensive Unit Tests for LogiQA Evaluator**:
  - Basic evaluation functionality with correct/incorrect model responses
  - Mixed results handling (partial correct answers)
  - Malformed dataset item detection and skipping (invalid option counts, out-of-range indices)
  - Unparseable model response handling
  - Custom parameter passing validation
  - Empty dataset handling
  - Prompt formatting verification
  - Extract letter (A-D) support validation
  - Correct option numeric-to-letter conversion testing
- **Enhanced Test Coverage**: Both evaluators now have 100% test coverage
- **Edge Case Testing**: Comprehensive coverage of malformed data, empty datasets, and error conditions

### Fixed
- **CommonsenseQA KeyError Bug**: Fixed evaluator crash when dataset items are missing the 'choices' key
- **LogiQA Unparseable Response Test**: Fixed test that was incorrectly passing due to accidental letter extraction from mock response text
- **Robust Error Handling**: Both evaluators now gracefully handle and skip malformed dataset items instead of crashing

### Changed
- **Improved Test Reliability**: All CommonsenseQA and LogiQA tests now pass consistently
- **Better Error Recovery**: Enhanced malformed data handling in both evaluators
- Removed 'skip' command line option as no longer relevant

## [0.5.0] - 2025-08-10

### Added
- Initial release of StudioEval
- Comprehensive evaluation framework for LLMs via LM Studio
- Support for multiple dataset types (HuggingFace and custom)
- CLI with flexible model selection and filtering options
- JSON-based configuration system for datasets and communication
- Parameter precedence system (CLI → config → defaults)
- Robust error handling and logging
- Comprehensive test suite (unit, integration, e2e)
- CSV output for evaluation results
- Version management system with `--version` support
- Documentation and examples

### Datasets Supported
- **HuggingFace**: ARC, GSM8K, MMLU, CommonSenseQA, LogiQA, TruthfulQA
- **Custom**: Grammar, Math, Custom MCQ

### Features
- Clean modular architecture with separation of concerns
- Mock client for testing without LM Studio dependency
- Advanced model selection (glob patterns, architecture filters)
- Performance metrics and timing statistics
- Reproducible evaluations with seed support

[Unreleased]: https://github.com/davealaw/StudioEval/compare/v0.11.1...HEAD
[0.11.1]: https://github.com/davealaw/StudioEval/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/davealaw/StudioEval/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/davealaw/StudioEval/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/davealaw/StudioEval/compare/v0.8.4...v0.9.0
[0.8.4]: https://github.com/davealaw/StudioEval/compare/v0.8.3...v0.8.4
[0.8.3]: https://github.com/davealaw/StudioEval/compare/v0.8.2...v0.8.3
[0.8.2]: https://github.com/davealaw/StudioEval/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/davealaw/StudioEval/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/davealaw/StudioEval/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/davealaw/StudioEval/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/davealaw/StudioEval/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/davealaw/StudioEval/releases/tag/v0.5.0
