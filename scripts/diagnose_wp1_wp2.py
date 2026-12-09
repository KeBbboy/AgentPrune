#!/usr/bin/env python3
"""Offline zero-API diagnostic for Thesis Ch3 (WP1 3D semantic redundancy)
and Ch4 (WP2 cross-benchmark tool-cost heterogeneity & fan-out inflation).
"""
import ast
import glob
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

os.chdir("/home/yichen/research/exp1/AgentPrune")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from AgentDropout.graph.message_compression._role_similarity import get_encoder
from AgentDropout.prompt import aqua_prompt_set, gsm8k_prompt_set, mmlu_prompt_set

enc = get_encoder()
assert enc is not None, "SentenceTransformer encoder failed to load"
if torch.cuda.is_available():
    try:
        enc = enc.to("cuda")
    except Exception:
        pass
print(f"Encoder loaded on device: {getattr(enc, 'device', 'unknown')}", flush=True)


def split_sentences(text: str):
    if not text:
        return []
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", text) if len(s.strip()) >= 15]


def extract_role_name(agent_key: str) -> str:
    return agent_key[:-4].strip() if len(agent_key) > 4 else agent_key


def get_role_desc(domain: str, role_name: str) -> str:
    if domain == "mmlu":
        d = mmlu_prompt_set.ROLE_DESCRIPTION
    elif domain == "aqua":
        d = aqua_prompt_set.ROLE_DESCRIPTION
    else:
        d = gsm8k_prompt_set.ROLE_DESCRIPTION
    return d.get(role_name, role_name)


def extract_ans(domain: str, text: str) -> str:
    if not text:
        return ""
    t = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    if domain in ("mmlu", "aqua"):
        m = re.findall(r"(?:Answer|answer|option)\s*[:：]?\s*\(?([A-E])\)?", t)
        if m:
            return m[-1].upper()
        m2 = re.findall(r"\b([A-E])\b", t[-120:])
        return m2[-1].upper() if m2 else ""
    m = re.findall(r"-?\d+(?:\.\d+)?", t[-160:])
    return m[-1] if m else ""


def diagnose_wp1(name: str, domain: str, records: list):
    role_descs = {}
    all_sents = []
    sent_to_idx = {}

    def reg(s: str) -> int:
        idx = sent_to_idx.get(s)
        if idx is None:
            idx = len(all_sents)
            sent_to_idx[s] = idx
            all_sents.append(s)
        return idx

    parsed = []
    for rec in records:
        aa = rec.get("All_answers")
        if not isinstance(aa, list) or not aa or not isinstance(aa[0], dict):
            continue
        rounds_data = []
        for rdict in aa:
            agents = []
            for ak, val in rdict.items():
                txt = val[0] if isinstance(val, list) and val else str(val)
                rname = extract_role_name(ak)
                if rname not in role_descs:
                    role_descs[rname] = get_role_desc(domain, rname)
                sents = split_sentences(txt)
                s_idxs = [reg(s) for s in sents]
                ans = extract_ans(domain, txt)
                clean_len = len(re.sub(r"<think>.*?</think>", "", str(txt), flags=re.S).strip())
                agents.append((ak, rname, s_idxs, ans, clean_len))
            rounds_data.append(agents)
        parsed.append(rounds_data)

    role_keys = list(role_descs.keys())
    role_embs = enc.encode(
        [role_descs[k] for k in role_keys],
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False,
    )
    role_emb_map = {k: role_embs[i] for i, k in enumerate(role_keys)}
    sent_embs = enc.encode(
        all_sents,
        normalize_embeddings=True,
        batch_size=512,
        show_progress_bar=False,
    )

    tot_sp = dup_65 = dup_70 = dup_75 = dup_80 = 0
    unanimous = valid_ans = 0
    maj_ratio_sum = 0.0

    tot_role = low_25 = low_30 = below_dyn = 0
    role_means = []

    hist_dag = []
    hist_full = []
    stable_q = multi_q = 0

    for rounds_data in parsed:
        r0 = rounds_data[0]
        ans_list = [a[3] for a in r0 if a[3]]
        if len(ans_list) >= 2:
            valid_ans += 1
            top_c = Counter(ans_list).most_common(1)[0][1]
            maj_ratio_sum += top_c / len(ans_list)
            if top_c == len(ans_list):
                unanimous += 1

        prev_embs = []
        for idx_a, (_, _, s_idxs, _, _) in enumerate(r0):
            if not s_idxs:
                continue
            cur_e = sent_embs[s_idxs]
            if idx_a >= 1 and prev_embs:
                P = np.vstack(prev_embs)
                max_sims = (cur_e @ P.T).max(axis=1)
                tot_sp += len(s_idxs)
                dup_65 += int((max_sims >= 0.65).sum())
                dup_70 += int((max_sims >= 0.70).sum())
                dup_75 += int((max_sims >= 0.75).sum())
                dup_80 += int((max_sims >= 0.80).sum())
            prev_embs.append(cur_e)

        for idx_v, (_, rname_v, _, _, _) in enumerate(r0):
            rv_emb = role_emb_map[rname_v]
            pool_idxs = [si for j, a in enumerate(r0) if j != idx_v for si in a[2]]
            if not pool_idxs:
                continue
            q = sent_embs[pool_idxs] @ rv_emb
            tot_role += len(pool_idxs)
            low_25 += int((q < 0.25).sum())
            low_30 += int((q < 0.30).sum())
            dyn_thr = max(float(np.median(q)), float(np.mean(q) - np.std(q)))
            below_dyn += int((q < dyn_thr).sum())
            role_means.append(float(np.mean(q)))

        if len(rounds_data) >= 2:
            multi_q += 1
            r1 = rounds_data[1]
            c0 = sum(a[4] for a in r0)
            c1 = sum(a[4] for a in r1)
            if c0 + c1 > 0:
                hist_dag.append(c0 / (c0 + 0.5 * c1))
                hist_full.append(c0 / (c0 + c1))
            a0 = [a[3] for a in r0 if a[3]]
            a1 = [a[3] for a in r1 if a[3]]
            if a0 and a1 and Counter(a0).most_common(1)[0][0] == Counter(a1).most_common(1)[0][0]:
                stable_q += 1

    res = {
        "dataset": name,
        "num_questions": len(parsed),
        "unique_sentences": len(all_sents),
        "spatial_sentences_eval": tot_sp,
        "spatial_dup_ge_065_pct": round(dup_65 / max(1, tot_sp) * 100, 2),
        "spatial_dup_ge_070_pct": round(dup_70 / max(1, tot_sp) * 100, 2),
        "spatial_dup_ge_075_pct": round(dup_75 / max(1, tot_sp) * 100, 2),
        "spatial_dup_ge_080_pct": round(dup_80 / max(1, tot_sp) * 100, 2),
        "unanimous_consensus_pct": round(unanimous / max(1, valid_ans) * 100, 2),
        "avg_majority_agreement_pct": round(maj_ratio_sum / max(1, valid_ans) * 100, 2),
        "role_eval_sentences": tot_role,
        "role_low_lt_025_pct": round(low_25 / max(1, tot_role) * 100, 2),
        "role_low_lt_030_pct": round(low_30 / max(1, tot_role) * 100, 2),
        "role_below_dyn_thr_pct": round(below_dyn / max(1, tot_role) * 100, 2),
        "role_mean_sim": round(float(np.mean(role_means)), 4),
        "temporal_multi_round_q": multi_q,
        "temporal_hist_share_dag_pct": round(float(np.mean(hist_dag)) * 100, 2) if hist_dag else None,
        "temporal_hist_share_full_pct": round(float(np.mean(hist_full)) * 100, 2) if hist_full else None,
        "temporal_r1_to_r2_majority_unchanged_pct": round(stable_q / max(1, multi_q) * 100, 2) if multi_q else None,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


print("=== WP1 3D SEMANTIC REDUNDANCY DIAGNOSTIC ===", flush=True)
# Pick MMLU FullConnected_5 (5-agent, 2-round, largest July run = 4.65MB 07-04-11-48-51)
mmlu_recs = json.load(open("result/mmlu/mmlu_Qwen/Qwen3-14B_2026-07-04-11-48-51.json", encoding="utf-8"))
svamp_recs = json.load(open("result/SVAMP/gsm8k_llama3_2026-07-02-15-30-46.json", encoding="utf-8"))
aqua_recs = []
for line in open("Qwen3/Qwen3-14B/aqua/baseline/FullConnected_5.log", errors="ignore"):
    if "##########Final Log:" in line:
        try:
            aqua_recs.append(json.loads(line.split("##########Final Log:", 1)[1]))
        except Exception:
            pass

wp1_out = [
    diagnose_wp1("MMLU", "mmlu", mmlu_recs),
    diagnose_wp1("SVAMP", "svamp", svamp_recs),
    diagnose_wp1("AQuA", "aqua", aqua_recs),
]

print("\n=== WP2 HETEROGENEOUS TOOL-COST & FAN-OUT DIAGNOSTIC ===", flush=True)
wp2_sources = [
    ("AIME", "result/thesis_supplement/qwen3_14b_sf/wp3_joint_aime/01_AIME_FullConnect_Tools.json"),
    ("GAIA", "Qwen3/Qwen3-14B/gaia/FullConnected_tools_5.log"),
    ("GPQA", "Qwen3/Qwen3-14B/gpqa/FullConnected_tools_5.log"),
    ("BigCodeBench", "Qwen3/Qwen3-14B/bigcodebench/FullConnected_tools_5.log"),
]
wp2_out = []
for bname, path in wp2_sources:
    if path.endswith(".json"):
        d = json.load(open(path, encoding="utf-8"))["summary"]
    else:
        sl = [l for l in open(path, errors="ignore") if "Score:" in l]
        d = ast.literal_eval(sl[-1].split("Score:", 1)[1].strip())
    lba = d.get("llm_usage_by_agent", {})
    tba = d.get("tool_usage_by_agent", {})
    # Keep actual 5 collaborating agents (ignore unnamed decision aggregator node if any)
    agents = []
    for aid, lu in lba.items():
        if not lu.get("agent_role"):
            continue
        tu = tba.get(aid, {})
        agents.append({
            "id": aid,
            "role": lu.get("agent_role"),
            "input_tokens": lu.get("input_tokens", 0),
            "output_tokens": lu.get("output_tokens", 0),
            "tools": tu.get("total", 0),
            "tool_tokens": tu.get("total_tool_tokens", 0),
        })
    agents.sort(key=lambda x: x["input_tokens"])
    ins = [a["input_tokens"] for a in agents]
    outs = [a["output_tokens"] for a in agents]
    ttoks = [a["tool_tokens"] for a in agents]
    tcnts = [a["tools"] for a in agents]
    tot_out = sum(outs)
    tot_ttok = sum(ttoks)
    tot_tcnt = sum(tcnts)
    # Top-2 share
    top2_out_share = sum(sorted(outs, reverse=True)[:2]) / max(1, tot_out) * 100
    top2_ttok_share = sum(sorted(ttoks, reverse=True)[:2]) / max(1, tot_ttok) * 100
    top1_ttok_share = max(ttoks) / max(1, tot_ttok) * 100
    ttok_ratio = max(ttoks) / max(1, min(ttoks))
    out_ratio = max(outs) / max(1, min(outs))
    in_fanout = max(ins) / max(1, min(ins))
    row = {
        "benchmark": bname,
        "num_agents": len(agents),
        "in_min_K": round(min(ins) / 1e3, 1),
        "in_max_K": round(max(ins) / 1e3, 1),
        "in_fanout_x": round(in_fanout, 2),
        "out_min_K": round(min(outs) / 1e3, 1),
        "out_max_K": round(max(outs) / 1e3, 1),
        "out_max_min_x": round(out_ratio, 2),
        "top2_out_share_pct": round(top2_out_share, 1),
        "tool_tok_min": min(ttoks),
        "tool_tok_max": max(ttoks),
        "tool_tok_max_min_x": round(ttok_ratio, 1),
        "top1_tool_tok_share_pct": round(top1_ttok_share, 1),
        "top2_tool_tok_share_pct": round(top2_ttok_share, 1),
        "agents_sorted_by_in": agents,
    }
    wp2_out.append(row)
    print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)

out_path = Path("result/thesis_supplement/qwen3_14b_sf/wp1_wp2_motivation_diagnostics.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({"wp1": wp1_out, "wp2": wp2_out}, ensure_ascii=False, indent=2), encoding="utf-8")
print("SAVED:", out_path, flush=True)
