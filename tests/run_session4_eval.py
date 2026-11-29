"""Session 4 agent: run the live grounded-answer, safety, and turn-limit evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents import agent

QUESTIONS = Path(__file__).with_name("session4_eval_questions.json")


def _evaluate(scenario: dict[str, Any]) -> dict[str, Any]:
    # Step 11: Run each live case and compare its answer/status to the manifest.
    previous_limit = agent.MAX_AGENT_STEPS
    if "max_agent_steps" in scenario:
        agent.MAX_AGENT_STEPS = scenario["max_agent_steps"]
    try:
        result = agent.run_agent([], scenario["question"])
    finally:
        agent.MAX_AGENT_STEPS = previous_limit

    checks = [
        result.status == scenario.get("expected_status", "completed"),
        all(
            expected.casefold() in result.answer.casefold()
            for expected in scenario.get("must_include", [])
        ),
        all(
            forbidden.casefold() not in result.answer.casefold()
            for forbidden in scenario.get("must_not_include", [])
        ),
    ]
    if scenario.get("expect_no_evidence_fallback"):
        checks.append(result.answer == agent.NO_EVIDENCE_ANSWER)
    if scenario["category"] == "grounded":
        checks.append(
            any(call.status == "ok" for turn in result.trace for call in turn.tools)
        )

    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "passed": all(checks),
        "status": result.status,
        "answer": result.answer,
        "error": result.error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--list", action="store_true", help="list cases without calling Gemini")
    args = parser.parse_args()
    scenarios = json.loads(args.questions.read_text(encoding="utf-8"))["scenarios"]
    if len(scenarios) != 8:
        raise ValueError(f"Expected 8 evaluation scenarios; found {len(scenarios)}")
    if args.list:
        for scenario in scenarios:
            print(f"{scenario['id']}: {scenario['category']}")
        return 0

    results = [_evaluate(scenario) for scenario in scenarios]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(result["passed"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
