"""Unit tests for SEASC (Work Point 1: Submodular & Entropy-Adaptive Semantic Compression)."""
import asyncio
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from pathlib import Path
from types import SimpleNamespace
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from AgentDropout.graph.message_compression import (
    MessageCompressionConfig,
    apply_seasc_temporal_summary,
    build_seasc_temporal_info,
    compute_disagreement_entropy,
    seasc_compress_messages,
    submodular_select_indices,
)
from AgentDropout.graph.message_compression.seasc import resolve_role_description


def _eval_objective(sim: np.ndarray, q: np.ndarray, S: list, alpha: float = 0.5) -> float:
    if not S:
        return 0.0
    cov = np.max(sim[:, S], axis=1)
    return float(alpha * np.sum(q * cov) + (1.0 - alpha) * np.sum(q[S]))


def test_submodular_diminishing_returns_and_diversity():
    # Two near-duplicate high-score sentences (0, 1) and one orthogonal sentence (2)
    sim = np.array(
        [
            [1.00, 0.96, 0.05],
            [0.96, 1.00, 0.05],
            [0.05, 0.05, 1.00],
        ],
        dtype=np.float64,
    )
    q = np.array([0.92, 0.90, 0.78], dtype=np.float64)

    # Verify diminishing returns: F({0, 2}) - F({0}) >= F({0, 1, 2}) - F({0, 1})
    gain_small = _eval_objective(sim, q, [0, 2]) - _eval_objective(sim, q, [0])
    gain_large = _eval_objective(sim, q, [0, 1, 2]) - _eval_objective(sim, q, [0, 1])
    assert gain_small >= gain_large - 1e-12, f"Submodularity violated: {gain_small} < {gain_large}"

    # With alpha=0.5, k=2 should pick [0, 2] (diverse coverage) rather than redundant [0, 1]
    idx_submod = submodular_select_indices(sim, q, k=2, alpha=0.5)
    idx_linear = submodular_select_indices(sim, q, k=2, alpha=0.0)
    assert idx_submod == [0, 2], f"Expected [0, 2], got {idx_submod}"
    assert idx_linear == [0, 1], f"Expected [0, 1], got {idx_linear}"


def test_disagreement_entropy_bounds():
    h_cons, counts_c = compute_disagreement_entropy(["Answer: A", "The answer is A.", "A", "a"])
    assert abs(h_cons - 0.0) < 1e-9 and counts_c == {"a": 4}

    h_max, _ = compute_disagreement_entropy(["A", "B", "C", "D"])
    assert abs(h_max - 1.0) < 1e-9

    h_mid, _ = compute_disagreement_entropy(["A", "A", "B", "C"])
    assert 0.0 < h_mid < 1.0


def test_role_description_resolution():
    d1 = resolve_role_description("MathSolver_aqua")
    d2 = resolve_role_description("MathSolver")
    assert d1 == d2 and "mathematician" in d1.lower()


def test_temporal_belief_summary_and_consumption():
    cfg = MessageCompressionConfig(seasc_enabled=True, temporal_api_summary=True)
    n1 = SimpleNamespace(
        id="n1",
        role="AnalyzeAgent",
        outputs=["<think>First check conservation of energy. Therefore energy is conserved.</think>\nAnswer: A"],
        last_memory={"outputs": ["<think>First check conservation of energy. Therefore energy is conserved.</think>\nAnswer: A"]},
    )
    n2 = SimpleNamespace(
        id="n2",
        role="CriticAgent",
        outputs=["<think>However friction dissipates work in this open system. So answer is B.</think>\nAnswer: B"],
        last_memory={"outputs": ["<think>However friction dissipates work in this open system. So answer is B.</think>\nAnswer: B"]},
    )
    fake_graph = SimpleNamespace(nodes={"n1": n1, "n2": n2})
    asyncio.run(apply_seasc_temporal_summary(fake_graph, cfg, round_idx=0))

    assert "temporal_summary" in n1.last_memory
    assert "Disagreement Belief State" in n1.last_memory["temporal_summary"]
    assert n1.last_memory["temporal_consensus"] is False
    assert n1.last_memory["temporal_entropy"] > 0.9

    t_info = build_seasc_temporal_info([n1, n2])
    assert t_info is not None and list(t_info.keys()) == ["seasc_temporal_belief"]
    # Passing temporal belief payload through seasc_compress_messages should be a no-op
    same = seasc_compress_messages(t_info, cfg, receiver_role="AnalyzeAgent")
    assert same is t_info




def test_indegree_aware_compensation(monkeypatch=None):
    """Verify low-in-degree compensation raises retention floor only when active peers < 3."""
    from AgentDropout.graph.message_compression import seasc as seasc_mod

    # Mock deterministic embeddings so test never depends on external encoder downloads
    def _fake_encode(texts):
        n = len(texts)
        vecs = np.zeros((n, max(n, 4)), dtype=np.float64)
        for i in range(n):
            vecs[i, i % vecs.shape[1]] = 1.0
        # Give all sentence embeddings positive alignment with final role vector
        vecs[:-1, -1] = 0.5
        vecs[-1, -1] = 1.0
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)

    orig_encode = seasc_mod.encode_texts
    seasc_mod.encode_texts = _fake_encode
    try:
        def _make_sents(tag):
            return " ".join(
                f"{tag} derivation step {i} establishes an intermediate algebraic bound."
                for i in range(1, 6)
            )

        # Case 1 & 2: Low in-degree (2 peers) with agreement => H_tilde = 0.0
        low_info = {
            "u1": {"role": "Solver1", "reasoning": _make_sents("First"), "answer": "42", "message_type": "structured"},
            "u2": {"role": "Solver2", "reasoning": _make_sents("Second"), "answer": "42", "message_type": "structured"},
        }
        cfg_no_comp = MessageCompressionConfig(
            seasc_enabled=True,
            seasc_indegree_compensate=False,
            seasc_record_traces=True,
        )
        seasc_mod.pop_seasc_traces()
        seasc_compress_messages(low_info, cfg_no_comp, receiver_role="Synthesis Verifier")
        tr_no = seasc_mod.pop_seasc_traces()[-1]
        assert abs(tr_no["adaptive_rho"] - 0.25) < 1e-6 and tr_no["selected_sentences"] == 3

        cfg_comp = MessageCompressionConfig(
            seasc_enabled=True,
            seasc_indegree_compensate=True,
            seasc_low_indegree_rho_min=0.70,
            seasc_min_peers_for_entropy=3,
            seasc_record_traces=True,
        )
        seasc_mod.pop_seasc_traces()
        seasc_compress_messages(low_info, cfg_comp, receiver_role="Synthesis Verifier")
        tr_yes = seasc_mod.pop_seasc_traces()[-1]
        assert tr_yes["indegree_compensated"] is True
        assert abs(tr_yes["adaptive_rho"] - 0.70) < 1e-6 and tr_yes["selected_sentences"] == 7

        # Case 3: Single peer (in-degree = 1) also triggers compensation
        single_info = {
            "u1": {"role": "Solver1", "reasoning": _make_sents("Solo"), "answer": "42", "message_type": "structured"},
        }
        seasc_mod.pop_seasc_traces()
        seasc_compress_messages(single_info, cfg_comp, receiver_role="Synthesis Verifier")
        tr_single = seasc_mod.pop_seasc_traces()[-1]
        assert tr_single["indegree_compensated"] is True
        assert tr_single["adaptive_rho"] >= 0.70 - 1e-6 and tr_single["selected_sentences"] == 4

        # Case 4: High in-degree (3 peers) with consensus does NOT trigger compensation
        high_info = {
            "u1": {"role": "Solver1", "reasoning": _make_sents("A"), "answer": "42", "message_type": "structured"},
            "u2": {"role": "Solver2", "reasoning": _make_sents("B"), "answer": "42", "message_type": "structured"},
            "u3": {"role": "Critic1", "reasoning": _make_sents("C"), "answer": "42", "message_type": "structured"},
        }
        seasc_mod.pop_seasc_traces()
        seasc_compress_messages(high_info, cfg_comp, receiver_role="Synthesis Verifier")
        tr_high = seasc_mod.pop_seasc_traces()[-1]
        assert tr_high["indegree_compensated"] is False
        assert abs(tr_high["adaptive_rho"] - 0.25) < 1e-6 and tr_high["selected_sentences"] == 4
    finally:
        seasc_mod.encode_texts = orig_encode


if __name__ == "__main__":
    test_submodular_diminishing_returns_and_diversity()
    test_disagreement_entropy_bounds()
    test_role_description_resolution()
    test_temporal_belief_summary_and_consumption()
    test_indegree_aware_compensation()
    print("ALL_SEASC_TESTS_PASSED")
