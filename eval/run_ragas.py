"""Automated RAG evaluation (Ragas) over the experiment grid.

For every config in experiments.yaml:
  1. query the live system (gateway /query, include_contexts=true, cache off) with parallel workers
  2. score answerable questions with Ragas: faithfulness, answer relevancy, context precision,
     context recall, answer correctness
  3. score abstention separately for unanswerable + irrelevant questions
  4. record latency from application instrumentation (timings_ms returned by the API)

Usage (inside the evaluator container, see docker-compose `evaluator` service):
  python run_ragas.py --configs baseline,chunk256 --limit 10
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx
import pandas as pd
import yaml

HERE = Path(__file__).parent
API = os.getenv("RAG_API_URL", "http://gateway:8080")
CONCURRENCY = int(os.getenv("EVAL_CONCURRENCY", "4"))
ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions_limitations"}
ABSTAIN_CATS = {"unanswerable", "irrelevant"}


def load_questions(path: Path) -> list[dict]:
    qs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return qs


# ------------------------------------------------------------------ 1. run the system
async def ask(client: httpx.AsyncClient, sem: asyncio.Semaphore, q: dict, cfg: dict) -> dict:
    payload = {"question": q["question"], "top_k": cfg.get("top_k"), "rerank": cfg.get("rerank"),
               "collection": cfg.get("collection"), "hybrid": cfg.get("hybrid"), "use_cache": False,
               "include_contexts": True}
    async with sem:
        for attempt in range(4):
            t0 = time.perf_counter()
            try:
                r = await client.post(f"{API}/query", json=payload, timeout=120)
                wall = time.perf_counter() - t0
                if r.status_code in (429, 503) and attempt < 3:
                    await asyncio.sleep(5 * (attempt + 1))  # LLM rate limit / backpressure
                    continue
                if r.status_code != 200:
                    return {**q, "error": f"HTTP {r.status_code}", "answer": "", "contexts": [], "abstained": False,
                            "latency_s": wall}
                d = r.json()
                return {**q, "answer": d["answer"], "contexts": d.get("contexts") or [], "abstained": d["abstained"],
                        "abstain_reason": d.get("abstain_reason"), "citations": d["citations"],
                        "latency_s": d["timings_ms"].get("total_ms", wall * 1000) / 1000,
                        "llm_ms": d["timings_ms"].get("llm_ms"), "retrieve_ms": d["timings_ms"].get("retrieve_ms"),
                        "prompt_tokens": d.get("usage", {}).get("prompt_tokens", 0),
                        "completion_tokens": d.get("usage", {}).get("completion_tokens", 0),
                        "cost_usd": d.get("cost_usd", 0.0), "error": None}
            except httpx.HTTPError as exc:
                if attempt == 3:
                    return {**q, "error": str(exc), "answer": "", "contexts": [], "abstained": False, "latency_s": None}
                await asyncio.sleep(2)
    raise RuntimeError("unreachable")


async def run_config(questions: list[dict], cfg: dict) -> list[dict]:
    sem = asyncio.Semaphore(CONCURRENCY)
    async with httpx.AsyncClient() as client:
        return await asyncio.gather(*(ask(client, sem, q, cfg) for q in questions))


# ------------------------------------------------------------------ 2. ragas scoring
def build_judge():
    from langchain_openai import ChatOpenAI
    from langchain_community.embeddings import FastEmbedEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    provider = os.getenv("JUDGE_PROVIDER", os.getenv("LLM_PROVIDER", "openai"))
    base = {"groq": "https://api.groq.com/openai/v1", "openai": "https://api.openai.com/v1",
            "gemini": "https://generativelanguage.googleapis.com/v1beta/openai"}[provider]
    key = os.getenv({"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}[provider], "")
    llm = ChatOpenAI(model=os.getenv("JUDGE_MODEL", "gpt-4.1-mini"), base_url=base, api_key=key,
                     temperature=0, max_retries=6, timeout=120)
    emb = FastEmbedEmbeddings(model_name=os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(emb)


JUDGE_PRICE_IN = float(os.getenv("JUDGE_PRICE_INPUT_PER_M", "0.40"))   # gpt-4.1-mini, USD per 1M tokens
JUDGE_PRICE_OUT = float(os.getenv("JUDGE_PRICE_OUTPUT_PER_M", "1.60"))
JUDGE_PRICE_CACHED = float(os.getenv("JUDGE_PRICE_CACHED_INPUT_PER_M") or JUDGE_PRICE_IN)  # gpt-4.1-mini: $0.10


def ragas_score(rows: list[dict]) -> tuple[pd.DataFrame, dict]:
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.metrics import (
        AnswerCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    from langchain_community.callbacks.openai_info import OpenAICallbackHandler

    llm, emb = build_judge()
    usage = OpenAICallbackHandler()  # counts judge tokens across all Ragas calls
    ds = EvaluationDataset.from_list([
        {"user_input": r["question"], "response": r["answer"], "retrieved_contexts": r["contexts"] or [""],
         "reference": r["reference"]} for r in rows
    ])
    # Ragas default strictness=3 (3 regenerated questions, cosine averaged). Groq rejected n>1, so the first grid used 1;
    # set RAGAS_STRICTNESS=1 to reproduce it. In Ragas 0.2.10 any noncommittal verdict among the 3 still zeroes the score.
    metrics = [Faithfulness(), ResponseRelevancy(strictness=int(os.getenv("RAGAS_STRICTNESS", "3"))),
               LLMContextPrecisionWithReference(), LLMContextRecall(), AnswerCorrectness()]
    res = evaluate(ds, metrics=metrics, llm=llm, embeddings=emb, raise_exceptions=False, show_progress=True,
                   callbacks=[usage],
                   run_config=RunConfig(max_workers=int(os.getenv("JUDGE_WORKERS", "4")), max_retries=8, max_wait=60, timeout=180))
    cached = min(usage.prompt_tokens, getattr(usage, "prompt_tokens_cached", 0) or 0)  # part of prompt_tokens
    judge = {"judge_calls": usage.successful_requests, "judge_prompt_tokens": usage.prompt_tokens,
             "judge_cached_tokens": cached, "judge_completion_tokens": usage.completion_tokens,
             "judge_cost_usd": round((usage.prompt_tokens - cached) / 1e6 * JUDGE_PRICE_IN + cached / 1e6 * JUDGE_PRICE_CACHED
                                     + usage.completion_tokens / 1e6 * JUDGE_PRICE_OUT, 4)}
    df = res.to_pandas()
    return df.rename(columns={"answer_relevancy": "answer_relevancy", "llm_context_precision_with_reference": "context_precision"}), judge


# ------------------------------------------------------------------ 3. main
def summarize(name: str, cfg: dict, rows: list[dict], scores: pd.DataFrame | None, judge: dict | None = None) -> dict:
    ans = [r for r in rows if r["category"] in ANSWERABLE]
    abst = [r for r in rows if r["category"] in ABSTAIN_CATS]
    lat = [r["latency_s"] for r in rows if r.get("latency_s") and not r.get("error")]
    out = {
        "config": name, **{k: cfg.get(k) for k in ("collection", "top_k", "rerank", "hybrid")},
        "n": len(rows), "errors": sum(1 for r in rows if r.get("error")),
        "abstention_accuracy": round(sum(r["abstained"] for r in abst) / max(1, len(abst)), 3),
        "unanswerable_abstain": round(statistics.mean([r["abstained"] for r in abst if r["category"] == "unanswerable"] or [0]), 3),
        "irrelevant_abstain": round(statistics.mean([r["abstained"] for r in abst if r["category"] == "irrelevant"] or [0]), 3),
        "false_abstention_rate": round(sum(r["abstained"] for r in ans) / max(1, len(ans)), 3),
        "avg_latency_s": round(statistics.mean(lat), 3) if lat else None,
        "p95_latency_s": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3) if lat else None,
        "avg_prompt_tokens": round(statistics.mean([r.get("prompt_tokens", 0) for r in rows]), 1),
        "total_cost_usd": round(sum(r.get("cost_usd", 0) for r in rows), 6),
        "ragas_strictness": int(os.getenv("RAGAS_STRICTNESS", "3")),
        **(judge or {}),
    }
    if scores is not None:
        for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"):
            if m in scores:
                out[m] = round(float(scores[m].mean(skipna=True)), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    # default: the assignment's 10 sample queries (professor's minimum); the full verified set is questions.jsonl
    ap.add_argument("--questions", default=str(HERE / "questions_sample10.jsonl"))
    ap.add_argument("--experiments", default=str(HERE / "experiments.yaml"))
    ap.add_argument("--configs", default="", help="comma-separated subset of config names")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    ap.add_argument("--no-ragas", action="store_true", help="only run system + abstention/latency metrics")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    questions = load_questions(Path(args.questions))
    if args.limit:
        questions = questions[: args.limit]
    exps = yaml.safe_load(Path(args.experiments).read_text())["configs"]
    if args.configs:
        wanted = set(args.configs.split(","))
        exps = {k: v for k, v in exps.items() if k in wanted}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for name, cfg in exps.items():
        print(f"\n=== config {name}: {cfg}", flush=True)
        rows = asyncio.run(run_config(questions, cfg))
        scores, judge = None, None
        ans_rows = [r for r in rows if r["category"] in ANSWERABLE and not r.get("error")]
        if not args.no_ragas and ans_rows:
            scores, judge = ragas_score(ans_rows)
            per_q = pd.DataFrame(ans_rows)[["id", "category"]].reset_index(drop=True).join(scores)
            per_q.to_csv(out_dir / f"{name}_ragas.csv", index=False)
        (out_dir / f"{name}_answers.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        s = summarize(name, cfg, rows, scores, judge)
        print(json.dumps(s, indent=2), flush=True)
        summaries.append(s)

    df = pd.DataFrame(summaries)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    df.to_csv(out_dir / f"summary_{stamp}.csv", index=False)
    df.to_csv(out_dir / "summary_latest.csv", index=False)
    (out_dir / "summary_latest.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    print("\n" + df.to_markdown(index=False))


if __name__ == "__main__":
    main()
