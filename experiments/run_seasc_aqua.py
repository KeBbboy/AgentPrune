"""Reproducible Work Point 1 evaluation script for SEASC on AQuA (tool-free MAS)."""
import os
import sys
import copy
import json
import time
import argparse
import asyncio
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("LLM_MAX_CONCURRENT_REQUESTS", "24")
os.environ.setdefault("LLM_RETRY_ATTEMPTS", "8")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from AgentDropout.graph.graph import Graph
from AgentDropout.graph.message_compression import (
    MessageCompressionConfig,
    pop_seasc_traces,
    set_message_compression_config,
)
from AgentDropout.llm.gpt_chat import configure_thinking
from AgentDropout.tools.reader.readers import JSONLReader
from AgentDropout.utils.globals import (
    Cost,
    PromptTokens,
    CompletionTokens,
    ReasoningTokens,
)
from dataset.aqua_dataset import aqua_data_process, aqua_get_predict


def get_fc_kwargs(n_agents: int):
    return {
        "initial_spatial_probability": 0.5,
        "fixed_spatial_masks": [[1 if i != j else 0 for i in range(n_agents)] for j in range(n_agents)],
        "initial_temporal_probability": 0.5,
        "fixed_temporal_masks": [[1 for _ in range(n_agents)] for _ in range(n_agents)],
        "node_kwargs": [{} for _ in range(n_agents)],
    }


async def run_aqua(args):
    configure_thinking(enable_thinking=args.enable_thinking, thinking_budget=args.thinking_budget)

    msg_cfg = MessageCompressionConfig(
        role_aware_compression=False,
        node_aware_aggregation=False,
        temporal_api_summary=args.use_temporal,
        seasc_enabled=True,
        seasc_alpha=args.alpha,
        seasc_rho_min=args.rho_min,
        seasc_rho_max=args.rho_max,
        seasc_use_entropy_adaptive=args.use_entropy,
        seasc_fixed_rho=args.fixed_rho,
        seasc_use_role_weights=args.use_role,
        seasc_record_traces=args.record_traces,
    )
    set_message_compression_config(msg_cfg)
    pop_seasc_traces()

    raw_ds = JSONLReader.parse_file("dataset/aqua/test.jsonl")
    records = aqua_data_process(raw_ds)
    if args.limit_questions > 0:
        records = records[: args.limit_questions]

    kwargs = get_fc_kwargs(args.num_agents)
    graph = Graph(
        domain="aqua",
        llm_name=args.model,
        agent_names=["MathSolver_aqua"] * args.num_agents,
        decision_method="FinalRefer",
        optimized_spatial=False,
        optimized_temporal=False,
        rounds=args.num_rounds,
        diff=False,
        dec=False,
        ours_message_config=msg_cfg,
        **kwargs,
    )

    Cost.instance().reset()
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()
    ReasoningTokens.instance().reset()

    t0 = time.perf_counter()
    correct = 0
    total = 0
    for i in range(0, len(records), args.batch_size):
        batch = records[i : i + args.batch_size]
        tasks = []
        for rec in batch:
            g = copy.deepcopy(graph)
            g.spatial_logits = graph.spatial_logits
            g.temporal_logits = graph.temporal_logits
            tasks.append(asyncio.create_task(g.arun({"task": rec["task"]}, args.num_rounds, case=True)))
        outputs = await asyncio.gather(*tasks)
        for out, rec in zip(outputs, batch):
            raw_ans = out[0][0] if isinstance(out[0], list) and out[0] else out[0]
            pred = aqua_get_predict(str(raw_ans))
            gt = str(rec["answer"]).strip().upper()
            if str(pred).strip().upper() == gt:
                correct += 1
            total += 1
        print(
            f"[SEASC-AQuA] {total}/{len(records)} acc={correct / total * 100:.2f}% "
            f"in={PromptTokens.instance().value / 1e6:.2f}M out={CompletionTokens.instance().value / 1e6:.2f}M",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    p_tok = float(PromptTokens.instance().value)
    c_tok = float(CompletionTokens.instance().value)
    cost_rmb = (p_tok * 0.0005 + c_tok * 0.0020) / 1000.0
    traces = pop_seasc_traces()

    res = {
        "arm": args.arm_name,
        "dataset": "aqua",
        "model": args.model,
        "limit_questions": len(records),
        "num_agents": args.num_agents,
        "num_rounds": args.num_rounds,
        "alpha": args.alpha,
        "use_entropy": args.use_entropy,
        "use_role": args.use_role,
        "use_temporal": args.use_temporal,
        "rho_min": args.rho_min,
        "rho_max": args.rho_max,
        "accuracy": round(correct / max(1, total) * 100.0, 2),
        "correct": correct,
        "total": total,
        "prompt_tokens": int(p_tok),
        "completion_tokens": int(c_tok),
        "reasoning_tokens": int(ReasoningTokens.instance().value),
        "api_cost_rmb": round(cost_rmb, 4),
        "elapsed_sec": round(elapsed, 2),
    }
    print("RESULT_JSON:" + json.dumps(res, ensure_ascii=False), flush=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        if traces:
            out_p.with_suffix(".traces.json").write_text(
                json.dumps(traces, indent=2, ensure_ascii=False), encoding="utf-8"
            )


def parse_bool(v: str) -> bool:
    return str(v).lower() in ("1", "true", "yes", "y", "t")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate SEASC on AQuA (Work Point 1).")
    p.add_argument("--arm_name", type=str, required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen3-14B")
    p.add_argument("--num_agents", type=int, default=5)
    p.add_argument("--num_rounds", type=int, default=1)
    p.add_argument("--limit_questions", type=int, default=254)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--rho_min", type=float, default=0.25)
    p.add_argument("--rho_max", type=float, default=0.75)
    p.add_argument("--fixed_rho", type=float, default=0.45)
    p.add_argument("--use_entropy", type=parse_bool, default=True)
    p.add_argument("--use_role", type=parse_bool, default=True)
    p.add_argument("--use_temporal", type=parse_bool, default=True)
    p.add_argument("--record_traces", type=parse_bool, default=True)
    p.add_argument("--enable_thinking", type=parse_bool, default=True)
    p.add_argument("--thinking_budget", type=int, default=8192)
    p.add_argument("--out_json", type=str, default="")
    args = p.parse_args()
    asyncio.run(run_aqua(args))
