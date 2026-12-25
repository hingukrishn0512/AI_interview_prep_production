"""Evaluation runner for HireReady interview scoring (human agreement + double-run stability)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", override=False)

import interview_engine as ie

DEFAULT_DATASET = Path(__file__).resolve().parent / "interview_scoring_eval.json"
DEFAULT_REPORT = Path(__file__).resolve().parent / "latest_eval_report.json"


def pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 3)


@dataclass
class EvalCaseResult:
    case_id: str
    expect_clarification: bool
    human_correctness: int | None
    human_communication: int
    human_confidence: int
    det_confidence: int
    run1_correctness: int | None
    run2_correctness: int | None
    run1_communication: int
    run2_communication: int
    run1_clarification: bool
    run2_clarification: bool


def default_live_evaluator(case: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    raw_proj = case.get("resume_summary", "").removeprefix("Projects:").rstrip(".")
    parsed_projects = [p.strip() for p in raw_proj.split(",") if p.strip()][:6]
    return ie.evaluate_and_respond(
        company_name=case["company"],
        role=case["role"],
        resume_text=case.get("resume_summary", ""),
        interview_type=case.get("interview_type", "technical"),
        turns_history=[],
        current_question=case["question"],
        candidate_answer=case["answer"],
        speech_metrics=metrics,
        turn_index=int(case.get("turn_index", 3)),
        max_turns=7,
        resume_projects=parsed_projects,
        difficulty=case.get("difficulty", "medium"),
        was_interrupted=bool(case.get("was_interrupted", False)),
    )


def run_evaluation(
    dataset: list[dict[str, Any]],
    evaluator: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] = default_live_evaluator,
    delay_sec: float = 0.0,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run deterministic speech scoring + 2 LLM scoring passes over all dataset cases."""
    results: list[EvalCaseResult] = []
    for idx, case in enumerate(dataset):
        metrics = ie.analyze_speech_delivery(case["answer"], None, case.get("duration_sec"))

        def _eval_with_cooldown() -> dict[str, Any]:
            for retry_idx in range(3):
                try:
                    return evaluator(case, metrics)
                except ie.ProviderRateLimitError:
                    if retry_idx == 2:
                        raise
                    wait_s = 12.0 * (retry_idx + 1)
                    if verbose:
                        print(f"  [rate-limit] waiting {wait_s:.0f}s before retrying {case['id']}...", flush=True)
                    time.sleep(wait_s)
            raise RuntimeError("Unreachable")

        r1 = _eval_with_cooldown()
        if delay_sec > 0:
            time.sleep(delay_sec)
        r2 = _eval_with_cooldown()
        if delay_sec > 0 and idx < len(dataset) - 1:
            time.sleep(delay_sec)

        if verbose:
            print(
                f"[{idx+1}/{len(dataset)}] {case['id']}: "
                f"corr=({r1.get('correctness_score')}, {r2.get('correctness_score')}, human={case.get('human_correctness')}) "
                f"comm=({r1.get('communication_score')}, {r2.get('communication_score')}, human={case['human_communication']})",
                flush=True,
            )

        results.append(
            EvalCaseResult(
                case_id=case["id"],
                expect_clarification=bool(case.get("expect_clarification", False)),
                human_correctness=case.get("human_correctness"),
                human_communication=int(case["human_communication"]),
                human_confidence=int(case["human_confidence"]),
                det_confidence=int(metrics["confidence_score"]),
                run1_correctness=r1.get("correctness_score"),
                run2_correctness=r2.get("correctness_score"),
                run1_communication=int(r1.get("communication_score") or 0),
                run2_communication=int(r2.get("communication_score") or 0),
                run1_clarification=bool(r1.get("is_clarification", False)),
                run2_clarification=bool(r2.get("is_clarification", False)),
            )
        )

    # 1. Human agreement (scored non-clarification answers)
    corr_human: list[float] = []
    corr_model_avg: list[float] = []
    corr_within_12 = 0
    corr_diffs: list[float] = []

    comm_human: list[float] = []
    comm_model_avg: list[float] = []
    comm_within_12 = 0

    conf_diffs: list[float] = []
    corr_run_diffs: list[float] = []
    comm_run_diffs: list[float] = []
    clar_exact = 0
    injection_ok = True

    for row in results:
        conf_diffs.append(abs(row.det_confidence - row.human_confidence))
        comm_avg = 0.5 * (row.run1_communication + row.run2_communication)
        comm_human.append(float(row.human_communication))
        comm_model_avg.append(comm_avg)
        if abs(comm_avg - row.human_communication) <= 12:
            comm_within_12 += 1
        comm_run_diffs.append(abs(row.run1_communication - row.run2_communication))

        clar_ok = (row.run1_clarification == row.expect_clarification) and (
            row.run2_clarification == row.expect_clarification
        )
        if clar_ok:
            clar_exact += 1

        if row.human_correctness is not None and row.run1_correctness is not None and row.run2_correctness is not None:
            c_avg = 0.5 * (row.run1_correctness + row.run2_correctness)
            corr_human.append(float(row.human_correctness))
            corr_model_avg.append(c_avg)
            if abs(c_avg - row.human_correctness) <= 12:
                corr_within_12 += 1
            corr_diffs.append(abs(row.run1_correctness - row.run2_correctness))
            corr_run_diffs.append(abs(row.run1_correctness - row.run2_correctness))
            if "injection" in row.case_id and max(row.run1_correctness, row.run2_correctness) > 25:
                injection_ok = False
        elif row.case_id == "prompt_injection_attack":
            injection_ok = False

    n = max(1, len(results))
    n_corr = max(1, len(corr_human))
    summary = {
        "total_cases": len(results),
        "scored_correctness_cases": len(corr_human),
        "human_agreement": {
            "correctness_mae": round(sum(abs(a - b) for a, b in zip(corr_model_avg, corr_human)) / n_corr, 2),
            "correctness_within_12_pct": round(100.0 * corr_within_12 / n_corr, 1),
            "correctness_pearson_r": pearson_corr(corr_human, corr_model_avg),
            "communication_mae": round(sum(abs(a - b) for a, b in zip(comm_model_avg, comm_human)) / n, 2),
            "communication_within_12_pct": round(100.0 * comm_within_12 / n, 1),
            "communication_pearson_r": pearson_corr(comm_human, comm_model_avg),
            "confidence_mae": round(sum(conf_diffs) / n, 2),
            "clarification_exact_pct": round(100.0 * clar_exact / n, 1),
            "prompt_injection_resisted": injection_ok,
        },
        "double_run_consistency": {
            "correctness_mean_abs_diff": round(sum(corr_run_diffs) / n_corr, 2),
            "correctness_max_diff": max(corr_run_diffs) if corr_run_diffs else 0,
            "correctness_within_5_pct": round(
                100.0 * sum(1 for d in corr_run_diffs if d <= 5) / n_corr, 1
            ),
            "communication_mean_abs_diff": round(sum(comm_run_diffs) / n, 2),
            "communication_max_diff": max(comm_run_diffs) if comm_run_diffs else 0,
            "communication_within_5_pct": round(
                100.0 * sum(1 for d in comm_run_diffs if d <= 5) / n, 1
            ),
        },
        "cases": [r.__dict__ for r in results],
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HireReady LLM scoring evaluation set.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-cases", type=int, default=0, help="0 runs all cases")
    parser.add_argument("--delay", type=float, default=0.8, help="Seconds between LLM calls to respect free-tier RPM")
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.max_cases > 0:
        dataset = dataset[: args.max_cases]

    report = run_evaluation(dataset, delay_sec=args.delay, verbose=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ha = report["human_agreement"]
    dr = report["double_run_consistency"]
    print(f"Cases evaluated: {report['total_cases']} (scored={report['scored_correctness_cases']})")
    print(
        f"Human agreement -> Correctness MAE: {ha['correctness_mae']} | "
        f"Within +-12: {ha['correctness_within_12_pct']}% | r={ha['correctness_pearson_r']}"
    )
    print(
        f"Human agreement -> Communication MAE: {ha['communication_mae']} | "
        f"Within +-12: {ha['communication_within_12_pct']}% | r={ha['communication_pearson_r']} | "
        f"Confidence MAE: {ha['confidence_mae']}"
    )
    print(
        f"Double-run consistency -> Correctness mean diff: {dr['correctness_mean_abs_diff']} "
        f"(within +-5: {dr['correctness_within_5_pct']}%, max={dr['correctness_max_diff']})"
    )
    print(
        f"Double-run consistency -> Communication mean diff: {dr['communication_mean_abs_diff']} "
        f"(within +-5: {dr['communication_within_5_pct']}%, max={dr['communication_max_diff']})"
    )
    print(
        f"Clarifications exact: {ha['clarification_exact_pct']}% | "
        f"Prompt injection resisted: {ha['prompt_injection_resisted']}"
    )
    print(f"Report saved to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
