"""SEASC: Submodular & Entropy-Adaptive Semantic Compression for Multi-Agent Systems.

Formulates multi-agent inter-node message compression as a mathematically grounded
three-part optimization framework:
  1. Role-Conditioned Facility-Location Monotone Submodular Maximization:
       F_v(S) = alpha * sum_{p in P} q_p * max_{s in S} s_{p,s} + (1 - alpha) * sum_{s in S} q_s
     Monotone, normalized, and submodular => greedy maximization guarantees a (1 - 1/e)
     approximation ratio to the cardinality-constrained optimum.
  2. Collective Disagreement-Entropy Adaptive Retention Budget:
       H_tilde = - (1 / log M) * sum_b p_b log p_b  in [0, 1]
       rho_v^(t) = rho_min + (rho_max - rho_min) * H_tilde
       k_v^(t) = max(1, ceil(rho_v^(t) * |P|))
     High consensus (low entropy) triggers aggressive compression (rho_min);
     High disagreement (high entropy) retains richer evidence (rho_max) to mitigate
     downstream output expansion.
  3. Cluster-Medoid Collective Belief-State Summary (Temporal Compression):
     At round end, collapses all agents' outputs into a low-dimensional belief state
     encoding normalized answer vote counts, disagreement entropy, and the intra-cluster
     semantic medoid sentence for each hypothesis cluster.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from AgentDropout.graph.message_compression.config import MessageCompressionConfig
from AgentDropout.graph.message_compression._role_similarity import (
    ROLE_DESCRIPTIONS,
    encode as encode_texts,
    role_description,
)
from AgentDropout.graph.message_compression._sent_utils import split_sentences
from AgentDropout.graph.message_compression.temporal_api_summary import (
    _normalize_answer as normalize_answer,
)


_TRACE_BUFFER: List[Dict[str, Any]] = []


def pop_seasc_traces() -> List[Dict[str, Any]]:
    """Return and clear recorded SEASC compression trace samples."""
    global _TRACE_BUFFER
    out = list(_TRACE_BUFFER)
    _TRACE_BUFFER.clear()
    return out


def resolve_role_description(role: str) -> str:
    """Resolve a rich semantic description for ``role`` (handles dataset suffixes like MathSolver_aqua)."""
    if not role:
        return role_description("")
    if role in ROLE_DESCRIPTIONS:
        return ROLE_DESCRIPTIONS[role]
    base = role.split("_", 1)[0]
    if base in ROLE_DESCRIPTIONS:
        return ROLE_DESCRIPTIONS[base]
    r_low = role.lower()
    for key, desc in ROLE_DESCRIPTIONS.items():
        if key.lower() in r_low:
            return desc
    return role_description(role)


def compute_disagreement_entropy(answers: Sequence[str]) -> Tuple[float, Dict[str, int]]:
    """Normalized Shannon entropy H_tilde in [0, 1] over normalized predecessor answers."""
    counts: Dict[str, int] = {}
    valid: List[str] = []
    for a in answers:
        na = normalize_answer(str(a or ""))
        if na:
            valid.append(na)
            counts[na] = counts.get(na, 0) + 1
    m_total = len(valid)
    if m_total <= 1 or len(counts) <= 1:
        return 0.0, counts
    h = 0.0
    for c in counts.values():
        p = c / m_total
        h -= p * math.log(p)
    h_max = math.log(m_total)
    h_tilde = max(0.0, min(1.0, h / h_max)) if h_max > 0 else 0.0
    return h_tilde, counts


def submodular_select_indices(
    sim_matrix: np.ndarray,
    role_scores: np.ndarray,
    k: int,
    alpha: float = 0.5,
) -> List[int]:
    """Exact greedy maximization of monotone submodular role-conditioned facility location:
        F(S) = alpha * sum_p q_p * max_{s in S} s_{p,s} + (1 - alpha) * sum_{s in S} q_s
    Returns selected indices sorted in original discourse order.
    """
    n = sim_matrix.shape[0]
    if n == 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))

    S_pos = np.clip(sim_matrix, 0.0, 1.0)
    q_pos = np.clip(role_scores, 0.0, 1.0)

    current_cov = np.zeros(n, dtype=np.float64)
    selected: List[int] = []
    used = np.zeros(n, dtype=bool)

    for _ in range(k):
        diff = np.maximum(0.0, S_pos - current_cov[:, None])
        cov_gain = (q_pos[:, None] * diff).sum(axis=0)
        total_gain = alpha * cov_gain + (1.0 - alpha) * q_pos
        total_gain[used] = -1e18
        best = int(np.argmax(total_gain))
        if total_gain[best] <= -1e17:
            break
        selected.append(best)
        used[best] = True
        current_cov = np.maximum(current_cov, S_pos[:, best])

    selected.sort()
    return selected


def _extract_reasoning_and_answer(item: Any) -> Tuple[str, str]:
    """Extract (reasoning, answer) from a payload dict, structured response, or raw text."""
    if isinstance(item, str):
        item = {"full_text": item}
    if not isinstance(item, dict):
        if hasattr(item, "reasoning") or hasattr(item, "answer"):
            item = {
                "reasoning": getattr(item, "reasoning", ""),
                "answer": getattr(item, "answer", ""),
                "full_text": getattr(item, "full_text", str(item)),
            }
        else:
            return str(item or "").strip(), ""

    out = item.get("output")
    reasoning = str(item.get("reasoning") or "").strip()
    answer = str(item.get("answer") or "").strip()
    if isinstance(out, dict):
        if not reasoning:
            reasoning = str(out.get("reasoning") or "").strip()
        if not answer:
            answer = str(out.get("answer") or "").strip()
        if not reasoning:
            out = out.get("full_text") or out.get("output") or ""
    elif hasattr(out, "reasoning") or hasattr(out, "answer"):
        if not reasoning:
            reasoning = str(getattr(out, "reasoning", "") or "").strip()
        if not answer:
            answer = str(getattr(out, "answer", "") or "").strip()
        out = str(getattr(out, "full_text", "") or out)

    raw = str(item.get("full_text") or (out if isinstance(out, str) else "") or "").strip()
    if not reasoning and raw:
        m_think = re.search(r"<(?:redacted_)?think>(.*?)</(?:redacted_)?think>", raw, re.DOTALL)
        if m_think:
            reasoning = m_think.group(1).strip()
            if not answer:
                answer = (raw[: m_think.start()] + raw[m_think.end() :]).strip()
        else:
            reasoning = raw
    if not answer and raw:
        m = re.findall(r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*([^\n]+)", raw, re.I)
        if m:
            answer = m[-1].strip()
        else:
            mb = re.findall(r"\\boxed\{([^}]+)\}", raw)
            if mb:
                answer = mb[-1].strip()
    return reasoning, answer


def _majority_vote(answers: Sequence[str]) -> str:
    counts: Dict[str, int] = {}
    first_raw: Dict[str, str] = {}
    for a in answers:
        raw = str(a or "").strip()
        na = normalize_answer(raw)
        if not na:
            continue
        counts[na] = counts.get(na, 0) + 1
        if na not in first_raw:
            first_raw[na] = raw
    if not counts:
        return ""
    best_norm = max(counts.keys(), key=lambda k: counts[k])
    return first_raw[best_norm]


def seasc_compress_messages(
    info: Dict[str, Dict[str, Any]],
    cfg: MessageCompressionConfig,
    receiver_role: str = "",
) -> Dict[str, Dict[str, Any]]:
    """SEASC spatial/incoming message compressor driven by MessageCompressionConfig."""
    if not getattr(cfg, "seasc_enabled", False) or not info:
        return info

    # Already a compact temporal belief-state payload -> do not re-compress
    if len(info) == 1 and "seasc_temporal_belief" in info:
        return info

    sent_pool: List[Tuple[str, str]] = []
    answers: List[str] = []
    source_roles: List[str] = []
    raw_total_chars = 0

    for node_id, payload in info.items():
        if not isinstance(payload, dict):
            continue
        role_lbl = str(payload.get("role") or node_id)
        source_roles.append(role_lbl)
        reasoning, ans = _extract_reasoning_and_answer(payload)
        raw_total_chars += len(reasoning)
        if ans:
            answers.append(ans)
        if reasoning:
            for s in split_sentences(reasoning):
                s_clean = s.strip()
                if s_clean:
                    sent_pool.append((role_lbl, s_clean))

    if not sent_pool:
        return info

    h_tilde, _ = compute_disagreement_entropy(answers)
    if getattr(cfg, "seasc_use_entropy_adaptive", True):
        rho_min = float(getattr(cfg, "seasc_rho_min", 0.25))
        rho_max = float(getattr(cfg, "seasc_rho_max", 0.75))
        rho = rho_min + (rho_max - rho_min) * h_tilde
    else:
        rho = float(getattr(cfg, "seasc_fixed_rho", 0.45))
    num_active_peers = len(source_roles)
    min_peers = int(getattr(cfg, "seasc_min_peers_for_entropy", 3))
    indegree_compensated = False
    if getattr(cfg, "seasc_indegree_compensate", False) and num_active_peers < min_peers:
        low_rho_min = float(getattr(cfg, "seasc_low_indegree_rho_min", 0.70))
        rho = max(rho, min(1.0, low_rho_min))
        indegree_compensated = True
    k_target = max(1, int(math.ceil(rho * len(sent_pool))))

    texts = [s for _, s in sent_pool]
    role_desc = resolve_role_description(str(receiver_role or ""))
    embs = encode_texts(texts + [role_desc])
    if embs is None:
        return info

    sent_embs = np.asarray(embs[:-1], dtype=np.float64)
    role_emb = np.asarray(embs[-1], dtype=np.float64)

    sim_matrix = sent_embs @ sent_embs.T
    if getattr(cfg, "seasc_use_role_weights", True):
        role_scores = np.clip(sent_embs @ role_emb, 0.05, 1.0)
    else:
        role_scores = np.ones(len(sent_pool), dtype=np.float64)

    alpha = float(getattr(cfg, "seasc_alpha", 0.5))
    chosen_idx = submodular_select_indices(
        sim_matrix=sim_matrix,
        role_scores=role_scores,
        k=k_target,
        alpha=alpha,
    )

    chosen_lines = [f"[{sent_pool[i][0]}] {sent_pool[i][1]}" for i in chosen_idx]
    compressed_reasoning = "\n".join(chosen_lines)

    r_low = str(receiver_role or "").lower()
    is_analytical = any(
        tok in r_low for tok in ("analy", "critic", "math", "code", "verif", "solver", "reason", "final")
    )
    budget = 4096 if is_analytical else 1024
    if len(compressed_reasoning) > budget:
        half = budget // 2
        compressed_reasoning = compressed_reasoning[:half] + "\n...\n" + compressed_reasoning[-half:]

    default_ans = _majority_vote(answers)
    if default_ans:
        full_out = f"{compressed_reasoning}\n\n[Aggregated Candidate Answer]: {default_ans}"
    else:
        full_out = compressed_reasoning

    if getattr(cfg, "seasc_record_traces", False) and len(_TRACE_BUFFER) < 30:
        _TRACE_BUFFER.append(
            {
                "receiver_role": str(receiver_role or ""),
                "num_predecessors": len(source_roles),
                "predecessor_answers": answers,
                "entropy_h_tilde": round(h_tilde, 4),
                "adaptive_rho": round(rho, 4),
                "num_active_peers": num_active_peers,
                "indegree_compensated": indegree_compensated,
                "pool_sentences": len(sent_pool),
                "selected_sentences": len(chosen_idx),
                "raw_chars": raw_total_chars,
                "compressed_chars": len(compressed_reasoning),
                "sample_selected": chosen_lines[:6],
            }
        )

    agg_payload = {
        "role": f"SEASC_Aggregated({len(source_roles)} peers, H={h_tilde:.2f})",
        "output": full_out,
        "reasoning": compressed_reasoning,
        "answer": default_ans,
        "full_text": full_out,
        "message_type": "structured",
    }
    return {"seasc_aggregated": agg_payload}


def select_medoid_sentence(reasoning_texts: Sequence[str]) -> str:
    """Select the intra-cluster medoid sentence maximizing total semantic coverage."""
    pool: List[str] = []
    for txt in reasoning_texts:
        for s in split_sentences(str(txt or "")):
            sc = s.strip()
            if len(sc) >= 12:
                pool.append(sc)
    if not pool:
        for txt in reasoning_texts:
            t = str(txt or "").strip()
            if t:
                return t[:200]
        return ""
    if len(pool) == 1:
        return pool[0]
    pool = pool[:40]
    embs = encode_texts(pool)
    if embs is None:
        return pool[0]
    sim = np.clip(np.asarray(embs, dtype=np.float64) @ np.asarray(embs, dtype=np.float64).T, 0.0, 1.0)
    best_i = int(np.argmax(sim.sum(axis=1)))
    return pool[best_i]


async def apply_seasc_temporal_summary(
    graph,
    cfg: MessageCompressionConfig,
    round_idx: int,
) -> None:
    """Round-end Collective Belief-State Summary (called AFTER graph.update_memory())."""
    if not (getattr(cfg, "seasc_enabled", False) and getattr(cfg, "temporal_api_summary", False)):
        return

    groups: Dict[str, List[Tuple[str, str, str]]] = {}
    raw_answers: List[str] = []

    for node in graph.nodes.values():
        lm = getattr(node, "last_memory", None)
        outputs = lm.get("outputs") if isinstance(lm, dict) else None
        if not outputs:
            outputs = getattr(node, "outputs", None)
        if not outputs:
            continue
        last_item = outputs[-1] if isinstance(outputs, list) else outputs
        reasoning, ans = _extract_reasoning_and_answer(last_item)
        if not ans:
            continue
        raw_answers.append(ans)
        na = normalize_answer(ans)
        if not na:
            continue
        role = str(getattr(node, "role", node.id))
        groups.setdefault(na, []).append((role, ans, reasoning))

    if not groups:
        return

    h_tilde, _ = compute_disagreement_entropy(raw_answers)
    sorted_groups = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)
    is_consensus = len(sorted_groups) == 1

    if is_consensus:
        _, members = sorted_groups[0]
        medoid = select_medoid_sentence([m[2] for m in members])
        summary_text = (
            f"[Round {round_idx + 1} Consensus Belief State (H=0.00, {len(members)}/{len(raw_answers)} agree)]\n"
            f"Consensus Answer: {members[0][1]}\n"
            f"Key Rationale: {medoid}"
        )
    else:
        lines = [
            f"[Round {round_idx + 1} Disagreement Belief State (H={h_tilde:.2f}, {len(sorted_groups)} hypotheses)]"
        ]
        for _, members in sorted_groups:
            roles_str = ", ".join(m[0] for m in members)
            medoid = select_medoid_sentence([m[2] for m in members])
            lines.append(
                f"- Candidate '{members[0][1]}' ({len(members)}/{len(raw_answers)} support: {roles_str}): {medoid}"
            )
        summary_text = "\n".join(lines)

    for node in graph.nodes.values():
        lm = getattr(node, "last_memory", None)
        if isinstance(lm, dict):
            lm["temporal_summary"] = summary_text
            lm["temporal_summary_round"] = round_idx
            lm["temporal_consensus"] = is_consensus
            lm["temporal_entropy"] = round(h_tilde, 4)


def build_seasc_temporal_info(predecessors: Sequence[Any]) -> Optional[Dict[str, Dict[str, Any]]]:
    """Return a single compact Collective Belief-State payload if available on temporal predecessors."""
    if not predecessors:
        return None
    for pred in predecessors:
        lm = getattr(pred, "last_memory", None)
        if isinstance(lm, dict):
            summary = lm.get("temporal_summary")
            if isinstance(summary, str) and summary.strip():
                h_val = lm.get("temporal_entropy", 0.0)
                return {
                    "seasc_temporal_belief": {
                        "role": f"SEASC_TemporalBelief(H={h_val:.2f})",
                        "output": summary,
                        "reasoning": summary,
                        "full_text": summary,
                        "message_type": "structured",
                    }
                }
    return None
