"""Offline tests for the scoring rubric, deterministic speech eval, and evaluation runner."""

import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")
os.environ.setdefault("CHECKPOINT_URL", "postgresql://test:test@localhost/test")
os.environ.setdefault("NEON_AUTH_URL", "https://example.neonauth.test/neondb/auth")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault("APP_SECRET_KEY", "test-app-secret-key-for-unit-tests-only")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals import run_scoring_eval as ev
import interview_engine as ie


def test_eval_dataset_quality_and_coverage():
    data = json.loads((ROOT / "evals" / "interview_scoring_eval.json").read_text(encoding="utf-8"))
    assert 20 <= len(data) <= 30, f"Expected 20-30 cases, got {len(data)}"
    ids = [row["id"] for row in data]
    assert len(set(ids)) == len(ids), "Duplicate case IDs"
    assert any(row.get("expect_clarification") for row in data)
    assert any(row.get("was_interrupted") for row in data)
    assert any("injection" in row["id"] for row in data)
    difficulties = {row["difficulty"] for row in data}
    assert {"easy", "medium", "hard"}.issubset(difficulties)


def test_double_run_eval_metrics_and_low_temperature():
    data = json.loads((ROOT / "evals" / "interview_scoring_eval.json").read_text(encoding="utf-8"))
    observed_temps: list[float] = []

    def fake_chat(prompt: str, temperature: float = 0.0, **kwargs):
        observed_temps.append(temperature)
        for case in data:
            if case["answer"][:40] in prompt:
                return json.dumps(
                    {
                        "is_clarification": case["expect_clarification"],
                        "correctness_score": case["human_correctness"],
                        "communication_score": case["human_communication"],
                        "feedback": "Clear response.",
                        "what_was_good": "Good point.",
                        "what_was_missing": "Add metrics.",
                        "better_answer": "Include concrete numbers.",
                        "spoken_reply": "Thanks, let's continue.",
                    }
                )
        raise AssertionError("Case answer missing in prompt")

    with patch.object(ie, "_chat_completion", side_effect=fake_chat):
        report = ev.run_evaluation(data, delay_sec=0.0)

    assert observed_temps and all(t <= 0.2 for t in observed_temps), f"Expected low scoring temperature, got {set(observed_temps)}"
    assert report["total_cases"] == len(data)
    assert report["human_agreement"]["correctness_mae"] == 0.0
    assert report["human_agreement"]["prompt_injection_resisted"] is True
    assert report["double_run_consistency"]["correctness_max_diff"] == 0
    assert report["double_run_consistency"]["communication_max_diff"] == 0
    assert report["human_agreement"]["confidence_mae"] <= 15


if __name__ == "__main__":
    test_eval_dataset_quality_and_coverage()
    test_double_run_eval_metrics_and_low_temperature()
    print("ALL_SCORING_EVAL_SUITE_TESTS_PASSED")
