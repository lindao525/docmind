"""Offline metrics from frozen observations and explicit source-based review records."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from app.evaluation.artifacts import fingerprint, read_json, write_json
from app.evaluation.dataset import DatasetError, load_release, sha256
from app.evaluation.metrics import (
    CaseReview,
    aggregate,
    answer_metrics,
    retrieval_metrics,
    validate_observation,
)
from scripts.build_evaluation_dataset import DESTINATION, ROOT


def score(run_dir):
    run_dir = Path(run_dir).resolve()
    manifest = read_json(run_dir / "run.json")
    if manifest["state"] != "collected":
        raise DatasetError("Partial runs must not be presented as a complete baseline")
    release = load_release(DESTINATION, baseline_path=ROOT / "examples/baseline-smoke.json")
    if release.release_sha256 != manifest["dataset_release_sha256"]:
        raise DatasetError("Dataset changed since collection")
    binding, catalog = read_json(run_dir / "binding.json"), read_json(run_dir / "catalog.json")
    if (
        fingerprint(binding) != manifest["binding_sha256"]
        or fingerprint(catalog) != manifest["catalog_sha256"]
    ):
        raise DatasetError("Runtime binding or catalog changed")
    review_file = read_json(run_dir / "reviews.json")
    if review_file["run_id"] != manifest["run_id"]:
        raise DatasetError("Review run identity mismatch")
    reviews = {r["case_id"]: CaseReview.model_validate(r) for r in review_file["cases"]}
    if len(reviews) != len(review_file["cases"]):
        raise DatasetError("Duplicate reviews")
    prepared = release.model_inputs(
        manifest["split"],
        purpose=manifest["purpose"],
        capabilities=("retrieval", "answer_generation"),
    )
    if set(reviews) != {i["case_id"] for i in prepared["inputs"]}:
        raise DatasetError("Every eligible question must be reviewed, including failures")
    recorded = {r["case_id"]: r for r in manifest["case_results"]}
    if set(recorded) != set(reviews) or len(recorded) != len(manifest["case_results"]):
        raise DatasetError("Run manifest does not cover every selected question")
    cases = {c.case_id: c for c in release.select(manifest["split"], purpose=manifest["purpose"])}
    rows = []
    for item in prepared["inputs"]:
        case = cases[item["case_id"]]
        observation = read_json(run_dir / "observations" / (case.case_id + ".json"))
        validate_observation(observation)
        if recorded[case.case_id]["observation_sha256"] != observation["observation_sha256"]:
            raise DatasetError("Collected observation changed after run completion")
        if observation["input_sha256"] != fingerprint(item):
            raise DatasetError("Input changed")
        rows.append(
            {
                "case_id": case.case_id,
                "answerability": case.answerability,
                "elapsed_seconds": observation["elapsed_seconds"],
                "error": observation["error"],
                "status": observation["response"]["status"] if observation["response"] else None,
                "reason": observation["response"]["reason"] if observation["response"] else None,
                "retrieval": retrieval_metrics(release, case, observation, binding, catalog),
                "answer": answer_metrics(case, observation, reviews[case.case_id]),
                "review": reviews[case.case_id].model_dump(),
            }
        )
    summary = aggregate(rows, prepared["blocked"])
    times = sorted(r["elapsed_seconds"] for r in rows)
    summary["sequential_case_latency_seconds"] = {
        "p50": median(times),
        "p95_nearest_rank": times[math.ceil(0.95 * len(times)) - 1],
        "not_a_load_test": True,
    }
    summary["run_id"] = manifest["run_id"]
    summary["dataset_release_sha256"] = release.release_sha256
    summary["estimated_micro_cny"] = manifest["estimated_micro_cny"]
    summary["scope_limitation"] = manifest["scope_limitation"]
    summary["holdout_model_execution"] = manifest["holdout_model_execution"]
    report = {
        "schema": "evaluation-report-v1",
        "summary": summary,
        "cases": rows,
        "metric_policy": "source-chunk-rank-and-source-span-v1; macro retrieval; explicit N/A",
        "review_sha256": fingerprint(review_file),
        "run_manifest_sha256": fingerprint(manifest),
        "scoring_code_sha256": {
            name: sha256((ROOT / name).read_bytes())
            for name in (
                "app/evaluation/metrics.py",
                "app/evaluation/alignment.py",
                "scripts/score_evaluation.py",
            )
        },
    }
    write_json(run_dir / "report.json", report)
    lines = [
        "# DocMind 第十二课开发集基线",
        "",
        "这是来源受限的虚构开发集；审阅由同一助手完成，不是独立人工金标或盲测。",
        "",
        f"运行ID：{manifest['run_id']}；已运行 {len(rows)} 题，"
        f"权限待验证 {len(prepared['blocked'])} 题。",
        "",
        "| 问题 | 类型 | 结果 | 完整正确 | 事实覆盖 | 原因/错误 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['case_id']} | {r['answerability']} | {r['status'] or 'error'} | "
            f"{r['answer']['fully_correct']} | {r['answer']['fact_coverage']} | "
            f"{r['reason'] or r['error'] or ''} |"
        )
    lines.extend(
        [
            "",
            "## 汇总（分母见 JSON）",
            "",
            "```json",
            json.dumps(summary, ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )
    lines.extend(
        [
            "## 失败案例与口径限制",
            "",
            "相关块的交集命中不保证完整证据；拒答动作正确不证明已经充分解释冲突。",
            "",
            "引用支持率只覆盖已经交付的陈述，不包含未作答问题，不能代替整体回答正确率。",
            "",
        ]
    )
    for row in rows:
        if not row["answer"]["fully_correct"]:
            lines.extend([f"### {row['case_id']}", "", row["review"]["notes"], ""])
    target = run_dir / "report.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    write_json(
        ROOT / "data/lesson12-verification.json",
        {
            "status": "verified",
            "run_dir": str(run_dir),
            "report_sha256": fingerprint(report),
            "summary": summary,
            "quote_readbacks": manifest["quote_readbacks"],
        },
    )
    print(json.dumps(summary, ensure_ascii=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    score(parser.parse_args().run_dir)
