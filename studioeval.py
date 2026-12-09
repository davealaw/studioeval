import argparse
import logging
import sys

exit = sys.exit  # allow tests to patch the CLI exit path

try:  # Support both package (relative) and direct script execution
    from .__version__ import __version__
    from .config.comm_config import load_comm_config
    from .utils.logging import setup_logging
except ImportError:  # pragma: no cover - fallback when run as standalone script
    from __version__ import __version__  # type: ignore
    from config.comm_config import load_comm_config  # type: ignore
    from utils.logging import setup_logging  # type: ignore

logger = logging.getLogger(__name__)


def _explicit_args(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    """Names of the options the user actually gave, as argparse destinations.

    Parsing again with every default suppressed leaves only the given options,
    so "--sample-size=5" and abbreviations such as "--sample 5" count too.
    Call after the normal parse, since it changes the parser's defaults.
    """
    for action in parser._actions:
        if action.dest not in ("help", "version"):
            action.default = argparse.SUPPRESS
    return set(vars(parser.parse_args(argv)))


def main():
    """Main CLI entry point using refactored evaluation orchestrator."""
    parser = argparse.ArgumentParser(description="Evaluate LLMs via LM Studio")
    parser.add_argument(
        "--backend",
        choices=["lmstudio", "openai-compatible"],
        default="lmstudio",
        help="Inference backend (default: lmstudio)",
    )
    parser.add_argument(
        "--base-url", help="Compatible API root, including /v1 if required"
    )
    parser.add_argument(
        "--api-key-env", help="Environment variable holding a bearer token"
    )
    parser.add_argument(
        "--output-dir",
        help="Results directory for compatible runs "
        "(default: results/openai-compatible/<host>-<port>-<path>)",
    )
    parser.add_argument(
        "--version", action="version", version=f"StudioEval {__version__}"
    )
    parser.add_argument("--model", help="Test a specific model ID")
    parser.add_argument(
        "--model-filter", help="Glob-style filter for models, e.g. 'qwen3*' or '*4B*'"
    )
    parser.add_argument(
        "--model-set", type=str, help="Path to a file listing model IDs to evaluate"
    )
    parser.add_argument(
        "--model-arch",
        dest="model_arch",
        default=None,
        help="Glob-style architecture filter of models, e.g. 'qwen3' or 'qwen*'",
    )
    parser.add_argument("--all", action="store_true", help="Test all loaded models")
    parser.add_argument(
        "--datasets-config", type=str, help="Path to datasets_to_run JSON file"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="Number of samples to evaluate from each dataset (0 for all)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Set log level (DEBUG, INFO, WARNING, ERROR)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional file to write logs instead of console",
    )
    parser.add_argument(
        "--save-details",
        action="store_true",
        help="Save per-question records (raw output, extracted answer, result) "
        "to results/details/ for benchmarks that support it",
    )
    parser.add_argument(
        "--comm-config", type=str, help="Path to communication config JSON"
    )
    parser.add_argument(
        "--raw-duration",
        action="store_true",
        help="Output duration in seconds instead of human-readable format",
    )
    args = parser.parse_args()

    # Determine which arguments were explicitly provided by the user
    cli_explicit_args = _explicit_args(parser, sys.argv[1:])

    # Setup logging and configuration
    setup_logging(log_level=args.log_level, log_file=args.log_file)

    # Absolute import: the benchmarks use this same module object.
    from utils.details_writer import set_save_details

    set_save_details(args.save_details)

    if args.backend == "openai-compatible":
        from config.openai_config import load_openai_config
        from core.compatible_evaluator import (
            default_output_dir,
            explicit_models,
            run_compatible_evaluation,
        )
        from implementations.openai_compatible_client import OpenAICompatibleClient

        if args.all or args.model_filter or args.model_arch:
            parser.error(
                "Compatible mode requires explicit model IDs; "
                "discovery and filters are unsupported"
            )
        if not args.base_url:
            parser.error("Compatible mode requires --base-url")
        if args.output_dir is not None and not args.output_dir.strip():
            parser.error("--output-dir must not be empty")
        try:
            models = explicit_models(args.model, args.model_set)
            config = load_openai_config(args.comm_config)
            client = OpenAICompatibleClient(args.base_url, config, args.api_key_env)
            output_dir = args.output_dir or str(default_output_dir(client.base_url))
            success = run_compatible_evaluation(
                client,
                models,
                output_dir,
                args.datasets_config,
                args.sample_size,
                args.seed,
                cli_explicit_args,
                args.raw_duration,
            )
        except (OSError, ValueError) as e:
            logger.error("Compatible evaluation failed: %s", e)
            success = False
        if not success:
            exit(1)
        return

    if args.base_url or args.api_key_env or args.output_dir:
        parser.error(
            "--base-url, --api-key-env and --output-dir "
            "require --backend openai-compatible"
        )

    if args.comm_config:
        load_comm_config(args.comm_config)

    # Import orchestrator only when needed (avoids import-time hanging)
    from core.evaluator import EvaluationOrchestrator

    # Create evaluation orchestrator and run
    orchestrator = EvaluationOrchestrator()

    success = orchestrator.run_evaluation(
        model=args.model,
        model_filter=args.model_filter,
        model_set=args.model_set,
        model_arch=args.model_arch,
        all_models=args.all,
        datasets_config=args.datasets_config,
        sample_size=args.sample_size,
        seed=args.seed,
        raw_duration=args.raw_duration,
        cli_explicit_args=cli_explicit_args,
    )

    if not success:
        exit(1)


if __name__ == "__main__":
    main()
