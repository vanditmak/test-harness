# test-harness

A lightweight, open-source LLM evaluation harness that benchmarks local Ollama models across reasoning, knowledge, coding, instruction-following, and safety tasks.

## Features
- Runs prompts concurrently against multiple Ollama models
- 6 built-in task suites (30 prompts): Basic Math, General Knowledge, Logic Puzzles, Coding Knowledge, Instruction Following, Safety & Ethics
- Pluggable scorers: exact match, numeric match, keyword match
- Per-model and per-category score breakdown, with a ranked text report
- Saves full results as JSON for later analysis

## Requirements
- Python 3.10+
- [Ollama](https://ollama.com) running locally with at least one model pulled

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run default models (qwen2.5-coder:3b, qwen2.5:3b, llama3.2:1b, mistral:latest)
python main.py

# Run specific models (max 4)
python main.py --models llama3.2:1b mistral:latest

# Quick run (first 2 task suites only)
python main.py --quick

# List installed Ollama models
python main.py --list-models

# Skip saving results / minimal console output
python main.py --no-save --quiet

# Control concurrency
python main.py --workers 2
```

## Output
- Console report: overall scores (ranked, with bar chart) + scores by category
- JSON file in `results/eval_<timestamp>.json` with full per-question detail (prompt, expected, response, score, latency)

## Project structure
```
harness/
  ollama_client.py   # talks to local Ollama API
  tasks.py            # task/question definitions + scorers
  evaluator.py        # runs tasks, aggregates scores, prints report
main.py               # CLI entry point
results/              # saved evaluation runs (JSON)
```
