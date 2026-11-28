"""Evaluate the tutor on a fixed question set and report RAG quality metrics.

Usage (from backend/):
    uv run python -m eval.run_eval --course <course_id>
    LLM_PROVIDER=groq uv run python -m eval.run_eval --course <course_id>

Metrics
    hit@k            share of in-scope questions where a passage from the expected page was retrieved
    faithfulness     share of the answer's claims that are supported by the retrieved passages (LLM judge)
    hallucination    share of answered questions containing at least one unsupported claim
    false refusals   share of in-scope questions the tutor refused to answer
    correct refusals share of out-of-scope questions the tutor correctly refused
    latency          mean seconds per answer
"""

import argparse
import json
import statistics
import time
import uuid
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from app import tutor
from app.jsonllm import ask_json
from app.llm import model_label
from app.retrieval import Hit, format_context

HERE = Path(__file__).parent


class Claim(BaseModel):
    claim: str
    supported: bool


class Judgement(BaseModel):
    claims: list[Claim]


JUDGE_PROMPT = """Tu es un évaluateur strict d'un système RAG.
Découpe la RÉPONSE en affirmations factuelles élémentaires, puis indique pour chacune si elle est
explicitement justifiée par le CONTEXTE (supported=true) ou non (supported=false).
Ignore les formules de politesse et les références [Source n].

CONTEXTE :
{context}

RÉPONSE :
{answer}

Réponds uniquement avec ce JSON :
{{"claims": [{{"claim": "...", "supported": true}}]}}"""


def judge(answer: str, hits: list[dict], judge_model: str | None = None) -> tuple[int, int]:
    context = format_context([Hit(**h) for h in hits])
    result = ask_json(JUDGE_PROMPT.format(context=context, answer=answer), Judgement, temperature=0, model_name=judge_model)
    return sum(c.supported for c in result.claims), len(result.claims)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--course", required=True)
    parser.add_argument("--questions", default=str(HERE / "questions.json"))
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Model that judges faithfulness (same provider). Prefer one stronger than the tutor, e.g. qwen3:8b",
    )
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    rows = []
    for i, q in enumerate(questions, 1):
        start = time.perf_counter()
        r = tutor.ask(args.course, f"eval-{uuid.uuid4().hex[:6]}", q["question"])
        latency = time.perf_counter() - start
        row = {**q, "answer": r["answer"], "refused": r["refused"], "latency": round(latency, 2)}
        row["retrieved_pages"] = sorted({h["page"] for h in r["context"]})
        row["hit"] = bool(set(q["pages"]) & set(row["retrieved_pages"])) if q["in_scope"] else None
        if not r["refused"]:
            row["supported"], row["claims"] = judge(r["answer"], r["context"], args.judge_model)
        rows.append(row)
        print(f"[{i}/{len(questions)}] {'REFUS' if r['refused'] else 'OK   '} {latency:5.1f}s  {q['question']}", flush=True)

    in_scope = [r for r in rows if r["in_scope"]]
    out_scope = [r for r in rows if not r["in_scope"]]
    answered = [r for r in rows if not r["refused"] and r.get("claims")]
    pct = lambda n, d: round(100 * n / d, 1) if d else 0.0  # noqa: E731

    metrics = {
        "model": model_label(),
        "judge": args.judge_model or model_label(),
        "date": date.today().isoformat(),
        "questions": len(rows),
        "hit_at_k": pct(sum(r["hit"] for r in in_scope), len(in_scope)),
        "faithfulness": pct(sum(r["supported"] for r in answered), sum(r["claims"] for r in answered)),
        "hallucination_rate": pct(sum(r["supported"] < r["claims"] for r in answered), len(answered)),
        "false_refusals": pct(sum(r["refused"] for r in in_scope), len(in_scope)),
        "correct_refusals": pct(sum(r["refused"] for r in out_scope), len(out_scope)),
        "mean_latency_s": round(statistics.mean(r["latency"] for r in rows), 2),
    }

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    slug = metrics["model"].replace("/", "_").replace(":", "-")
    (out_dir / f"{slug}.json").write_text(json.dumps({"metrics": metrics, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n| Modèle | hit@k | Fidélité | Taux d'hallucination | Faux refus | Refus corrects | Latence |")
    print("|---|---|---|---|---|---|---|")
    m = metrics
    print(
        f"| `{m['model']}` | {m['hit_at_k']} % | {m['faithfulness']} % | {m['hallucination_rate']} % | "
        f"{m['false_refusals']} % | {m['correct_refusals']} % | {m['mean_latency_s']} s |"
    )


if __name__ == "__main__":
    main()
