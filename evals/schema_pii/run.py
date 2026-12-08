"""PII-detection eval for the LLM schema analyzer (review item 16).

Sends each labelled table in dataset.yaml through the same prompt and
structured-output call as LLMAnalyzer, then scores the is_pii / pii_type
answers against the labels.

Metrics per model:
  precision, recall, F1   is the column PII at all (binary)
  direct_recall           share of direct identifiers flagged as direct
                          identifiers; these are the columns that
                          pii_handling="surrogate" removes from training,
                          so a miss here means real identifiers are learned
  type_accuracy           correct pii_type among true-PII columns flagged as PII

Usage (calls the APIs, costs money; one request per table per model per repeat):
    python evals/schema_pii/run.py --models claude-sonnet-4-6,claude-haiku-4-5,gpt-4o
    python evals/schema_pii/run.py --models gpt-4o-mini --repeats 3 --json out.json

Models whose provider key is not set are skipped. Model names starting with
"claude" use Anthropic; anything else uses OpenAI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DATASET = Path(__file__).with_name("dataset.yaml")


@dataclass
class Prediction:
    is_pii: bool
    pii_type: str | None


@dataclass
class Score:
    model: str
    n_columns: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    direct_total: int = 0
    direct_hit: int = 0
    type_total: int = 0
    type_hit: int = 0
    cost_usd: float = 0.0
    mistakes: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def direct_recall(self) -> float:
        return self.direct_hit / self.direct_total if self.direct_total else 0.0

    @property
    def type_accuracy(self) -> float:
        return self.type_hit / self.type_total if self.type_total else 0.0


def load_dataset(path: Path = DATASET) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = yaml.safe_load(path.read_text())["tables"]
    return tables


def score_table(score: Score, table: dict[str, Any], preds: dict[str, Prediction]) -> None:
    """Add one table's predictions to *score*. A column the model omitted counts as not PII."""
    for col in table["columns"]:
        label: str = col["label"]
        accepted = {label, *col.get("also_accept", [])}
        pred = preds.get(col["name"], Prediction(False, None))
        truth_pii = label != "none"
        where = f"{table['name']}.{col['name']}"
        score.n_columns += 1

        if truth_pii and pred.is_pii:
            score.tp += 1
        elif pred.is_pii:
            score.fp += 1
            score.mistakes.append(f"{where}: flagged {pred.pii_type}, labelled none")
        elif truth_pii:
            score.fn += 1
            score.mistakes.append(f"{where}: missed, labelled {label}")

        if label == "direct_identifier":
            score.direct_total += 1
            score.direct_hit += pred.is_pii and pred.pii_type == "direct_identifier"
        if truth_pii and pred.is_pii:
            score.type_total += 1
            if pred.pii_type in accepted:
                score.type_hit += 1
            else:
                score.mistakes.append(f"{where}: typed {pred.pii_type}, labelled {label}")


def predict_table(
    table: dict[str, Any], model: str, provider: str
) -> tuple[dict[str, Prediction], float]:
    """Ask *model* about one table using the analyzer's own prompt and output schema."""
    from synthforge.core.schema import ColumnProfile, SchemaProfile
    from synthforge.profiler import llm_analyzer

    profile = SchemaProfile(
        row_count=table["row_count"],
        columns=[ColumnProfile(name=c["name"], dtype=c["dtype"], nullable=True)
                 for c in table["columns"]],
    )
    summaries = {c["name"]: c["summary"] for c in table["columns"]}
    prompt = llm_analyzer._build_schema_prompt(profile, summaries)
    result = llm_analyzer._call_llm(
        prompt, llm_analyzer._SCHEMA_SYSTEM, model, provider,  # type: ignore[arg-type]
        llm_analyzer._SchemaAnalysisOutput, purpose="pii_eval",
    )
    preds = {c.name: Prediction(c.is_pii, c.pii_type) for c in result.parsed.columns}
    return preds, result.cost_usd or 0.0


def provider_for(model: str) -> str:
    return "anthropic" if model.startswith("claude") else "openai"


def evaluate(model: str, tables: list[dict[str, Any]], repeats: int = 1) -> Score:
    score = Score(model=model)
    for _ in range(repeats):
        for table in tables:
            preds, cost = predict_table(table, model, provider_for(model))
            score.cost_usd += cost
            score_table(score, table, preds)
    return score


def format_table(scores: list[Score]) -> str:
    lines = [
        "| model | columns | precision | recall | F1 | direct_recall | type_accuracy | cost_usd |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in scores:
        lines.append(
            f"| {s.model} | {s.n_columns} | {s.precision:.2f} | {s.recall:.2f} | {s.f1:.2f} "
            f"| {s.direct_recall:.2f} | {s.type_accuracy:.2f} | {s.cost_usd:.4f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", default="claude-sonnet-4-6,claude-haiku-4-5,gpt-4o")
    ap.add_argument("--repeats", type=int, default=1,
                    help="runs per model; scores are pooled across runs")
    ap.add_argument("--json", type=Path, help="also write scores and mistakes here")
    args = ap.parse_args(argv)

    tables = load_dataset()
    keys = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
    scores: list[Score] = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        if not os.environ.get(keys[provider_for(model)]):
            print(f"skip {model}: {keys[provider_for(model)]} not set", file=sys.stderr)
            continue
        scores.append(evaluate(model, tables, args.repeats))

    if not scores:
        print("No model could be run.", file=sys.stderr)
        return 1
    print(format_table(scores))
    for s in scores:
        if s.mistakes:
            print(f"\n{s.model} mistakes:")
            print("\n".join(f"  - {m}" for m in s.mistakes))
    if args.json:
        args.json.write_text(json.dumps(
            [{**asdict(s), "precision": s.precision, "recall": s.recall, "f1": s.f1,
              "direct_recall": s.direct_recall, "type_accuracy": s.type_accuracy}
             for s in scores], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
