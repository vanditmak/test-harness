#!/usr/bin/env python3
"""
Open-source AI evaluation harness using Ollama.
Defaults to four models from the installed list the user provided.
"""

import argparse
import sys

from harness.evaluator import print_report, run_evaluation, save_results
from harness.ollama_client import get_available_models
from harness.tasks import TASKS

DEFAULT_MODELS = [
    "qwen2.5-coder:3b",
    "qwen2.5:3b",
    "llama3.2:1b",
    "mistral:latest",
]


def banner():
    print(
        "Open-Source AI Evaluation Harness\n"
        "Models: Ollama (local) | Tasks: benchmark suites\n"
    )


def main():
    parser = argparse.ArgumentParser(description="LLM evaluation harness using Ollama")
    parser.add_argument("--models", nargs="+", help="Ollama model names to evaluate")
    parser.add_argument("--quick", action="store_true", help="Run only first 2 task suites")
    parser.add_argument("--list-models", action="store_true", help="List available Ollama models")
    parser.add_argument("--no-save", action="store_true", help="Do not save results to file")
    parser.add_argument("--quiet", action="store_true", help="Minimal output")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of concurrent model requests per question",
    )
    args = parser.parse_args()

    banner()

    if args.list_models:
        models = get_available_models()
        if models:
            print("Available Ollama models:")
            for model in models:
                print(f"  - {model}")
        else:
            print("No models found. Make sure Ollama is running.")
        sys.exit(0)

    if args.models:
        models = args.models
    else:
        installed = get_available_models()
        models = DEFAULT_MODELS
        missing = [model for model in DEFAULT_MODELS if model not in installed]
        if missing:
            print("Warning: some default models are not currently installed:")
            print("  " + ", ".join(missing))

    if not models:
        print("No models available for evaluation.")
        sys.exit(1)

    if len(models) != len(set(models)):
        print("Duplicate model names detected. Please provide 4 different models.")
        sys.exit(1)

    models = models[:4]

    tasks = TASKS[:2] if args.quick else TASKS
    print(f"Running {len(tasks)} task suites on models: {', '.join(models)}")

    results = run_evaluation(
        models=models,
        tasks=tasks,
        verbose=not args.quiet,
        workers=args.workers,
    )
    print_report(results)

    if not args.no_save:
        path = save_results(results)
        print(f"Results saved to: {path}")

    return results


if __name__ == "__main__":
    main()
