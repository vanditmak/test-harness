"""
Evaluator - Core harness engine.
Runs all tasks against all models and collects results.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Optional

from harness.ollama_client import ask_model
from harness.tasks import TASKS


def run_evaluation(
    models: list[str],
    tasks: list = None,
    verbose: bool = True,
    workers: Optional[int] = None,
) -> dict:
    """
    Run all benchmark tasks against all models.
    Returns a structured results dict.
    """
    if tasks is None:
        tasks = TASKS

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "models": models,
        "summary": {},
        "by_category": {},
        "detailed": [],
    }

    if workers is None or workers < 1:
        workers = len(models)

    for task in tasks:
        task_name = task["name"]
        category = task["category"]
        scorer = task["scorer"]
        items = task["items"]

        if verbose:
            print(f"\n{'=' * 55}")
            print(f"Task: {task_name}  [{category}]")
            print(f"{'=' * 55}")

        for model in models:
            results["summary"].setdefault(model, {"score": 0, "total": 0, "correct": 0})
            results["by_category"].setdefault(model, {})
            results["by_category"][model].setdefault(category, {"score": 0, "total": 0})

        for item in items:
            prompt = item["prompt"]
            expected = item["expected"]

            if verbose:
                print(f"\n  Q: {prompt[:80]}...")

            model_results = {}
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(ask_model, model, prompt): model
                    for model in models
                }

                for future in as_completed(future_map):
                    model = future_map[future]
                    result = future.result()
                    response = result["response"]
                    time_ms = result["time_ms"]
                    error = result["error"]
                    score = 0.0 if error else scorer(response, expected)

                    model_results[model] = {
                        "response": response,
                        "time_ms": time_ms,
                        "error": error,
                        "score": score,
                    }

            for model in models:
                result = model_results[model]
                response = result["response"]
                time_ms = result["time_ms"]
                error = result["error"]
                score = result["score"]

                results["summary"][model]["total"] += 1
                results["summary"][model]["correct"] += score
                results["by_category"][model][category]["total"] += 1
                results["by_category"][model][category]["score"] += score

                results["detailed"].append(
                    {
                        "model": model,
                        "task": task_name,
                        "category": category,
                        "prompt": prompt,
                        "expected": expected,
                        "response": response[:300],
                        "score": score,
                        "time_ms": time_ms,
                        "error": error,
                    }
                )

                if verbose:
                    status = "OK" if score >= 0.5 else "NO"
                    print(f"    {status} [{model}] score={score:.2f} | {time_ms}ms")
                    if response:
                        print(f"       -> {response[:100]}")

    for model in models:
        summary = results["summary"][model]
        summary["score"] = round((summary["correct"] / summary["total"]) * 100, 1) if summary["total"] else 0

        for category in results["by_category"][model]:
            cat = results["by_category"][model][category]
            cat["score"] = round((cat["score"] / cat["total"]) * 100, 1) if cat["total"] else 0

    return results


def save_results(results: dict, output_dir: str = "results") -> str:
    """Save results to JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{output_dir}/eval_{results['run_id']}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return filename


def print_report(results: dict):
    """Print a formatted summary report."""
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)
    print(f"Run ID : {results['run_id']}")
    print(f"Time   : {results['timestamp']}")
    print(f"Models : {', '.join(results['models'])}")
    print()

    print("OVERALL SCORES")
    print("-" * 40)
    sorted_models = sorted(results["summary"].items(), key=lambda x: x[1]["score"], reverse=True)
    for rank, (model, summary) in enumerate(sorted_models, 1):
        bar = "█" * int(summary["score"] / 5) + "░" * (20 - int(summary["score"] / 5))
        print(f"  #{rank} {model:<20} {bar} {summary['score']}%")

    print()
    print("SCORES BY CATEGORY")
    print("-" * 40)

    all_categories = set()
    for model in results["by_category"]:
        all_categories.update(results["by_category"][model].keys())

    for category in sorted(all_categories):
        print(f"\n  [{category}]")
        for model in results["models"]:
            category_score = results["by_category"].get(model, {}).get(category, {}).get("score", 0)
            print(f"    {model:<25} {category_score:.1f}%")

    print("\n" + "=" * 60)
    if sorted_models:
        print(f"Winner: {sorted_models[0][0]} with {sorted_models[0][1]['score']}%")
    else:
        print("Winner: N/A")
    print("=" * 60)
