"""Reproducible Work Point 1 evaluation script for SEASC on MMLU (tool-free MAS)."""
import os
import sys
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
from AgentDropout.utils.globals import (
    Cost,
    PromptTokens,
    CompletionTokens,
    CachedTokens,
    ReasoningTokens,
)
from dataset.mmlu_dataset import MMLUDataset
from dataset.MMLU.download import download as download_mmlu
from experiments.evaluate_mmlu import evaluate as evaluate_mmlu


def get_fc_kwargs(n_agents: int):
    return {
        "initial_spatial_probability": 0.5,
        "fixed_spatial_masks": [[1 if i != j else 0 for i in range(n_agents)] for j in range(n_agents)],
        "initial_temporal_probability": 0.5,
        "fixed_temporal_masks": [[1 for _ in range(n_agents)] for _ in range(n_agents)],
        "node_kwargs": [{} for _ in range(n_agents)],
    }


async def run_arm(args):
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

    from AgentDropout.graph.message_compression._role_similarity import get_encoder
    enc = get_encoder()
    print(
        f"[SEASC-MMLU] arm={args.arm_name} rounds={args.num_rounds} "
        f"alpha={args.alpha} entropy={args.use_entropy} role={args.use_role} "
        f"temporal={args.use_temporal} encoder_loaded={bool(enc)}",
        flush=True,
    )

    kwargs = get_fc_kwargs(args.num_agents)
    Cost.instance().reset()
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()
    CachedTokens.instance().reset()
    ReasoningTokens.instance().reset()

    download_mmlu()
    dataset_val = MMLUDataset("val")
    graph = Graph(
        domain="mmlu",
        llm_name=args.model,
        agent_names=["AnalyzeAgent"] * args.num_agents,
        decision_method="FinalRefer",
        optimized_spatial=False,
        optimized_temporal=False,
        rounds=args.num_rounds,
        diff=False,
        dec=False,
        ours_message_config=msg_cfg,
        **kwargs,
    )

    t0 = time.perf_counter()
    score = await evaluate_mmlu(
        graph=graph,
        dataset=dataset_val,
        num_rounds=args.num_rounds,
        limit_questions=args.limit_questions,
        eval_batch_size=args.batch_size,
        args=args,
    )
    elapsed = time.perf_counter() - t0
    p_tok = float(PromptTokens.instance().value)
    c_tok = float(CompletionTokens.instance().value)
    cost_rmb = (p_tok * 0.0005 + c_tok * 0.0020) / 1000.0

    traces = pop_seasc_traces()
    res = {
        "arm": args.arm_name,
        "dataset": "mmlu",
        "model": args.model,
        "limit_questions": args.limit_questions,
        "num_agents": args.num_agents,
        "num_rounds": args.num_rounds,
        "alpha": args.alpha,
        "use_entropy": args.use_entropy,
        "use_role": args.use_role,
        "use_temporal": args.use_temporal,
        "rho_min": args.rho_min,
        "rho_max": args.rho_max,
        "fixed_rho": args.fixed_rho,
        "accuracy": round(float(score) * 100.0, 2),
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
    p = argparse.ArgumentParser(description="Evaluate SEASC on MMLU (Work Point 1).")
    p.add_argument("--arm_name", type=str, required=True)
    p.add_argument("--model", type=str, default="Qwen/Qwen3-14B")
    p.add_argument("--num_agents", type=int, default=5)
    p.add_argument("--num_rounds", type=int, default=1)
    p.add_argument("--limit_questions", type=int, default=153)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--rho_min", type=float, default=0.25)
    p.add_argument("--rho_max", type=float, default=0.75)
    p.add_argument("--fixed_rho", type=float, default=0.45)
    p.add_argument("--use_entropy", type=parse_bool, default=True)
    p.add_argument("--use_role", type=parse_bool, default=True)
    p.add_argument("--use_temporal", type=parse_bool, default=True)
    p.add_argument("--record_traces", type=parse_bool, default=False)
    p.add_argument("--enable_thinking", type=parse_bool, default=True)
    p.add_argument("--thinking_budget", type=int, default=8192)
    p.add_argument("--out_json", type=str, default="")
    p.add_argument("--mode", type=str, default="FullConnected")
    p.add_argument("--domain", type=str, default="mmlu")
    p.add_argument("--llm_name", type=str, default="Qwen/Qwen3-14B")
    args = p.parse_args()
    args.llm_name = args.model
    asyncio.run(run_arm(args))
