import sys
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import AgentDropout.agents  # noqa: F401
import AgentDropout.prompt  # noqa: F401
from AgentDropout.graph.graph import Graph
from experiments.run_aime import configure_taylor_prune


def _make_graph(seed: int = 42) -> Graph:
    n = 5
    fixed_s = [[1 if i != j else 0 for i in range(n)] for j in range(n)]
    fixed_t = [[1 for _ in range(n)] for _ in range(n)]
    g = Graph(
        domain="aime",
        llm_name="Qwen/Qwen3-14B",
        agent_names=["BenchmarkAgent"] * n,
        decision_method="FinalRefer",
        optimized_spatial=True,
        optimized_temporal=True,
        rounds=1,
        fixed_spatial_masks=fixed_s,
        fixed_temporal_masks=fixed_t,
    )
    with torch.no_grad():
        g.spatial_logits.copy_(torch.linspace(-1.0, 1.0, g.spatial_logits.numel()))
        g.temporal_logits.copy_(torch.linspace(-1.2, 1.2, g.temporal_logits.numel()))
    g.spatial_logits.grad = torch.arange(1, g.spatial_logits.numel() + 1, dtype=torch.float32) * 0.05
    g.temporal_logits.grad = torch.arange(g.temporal_logits.numel(), 0, -1, dtype=torch.float32) * 0.05
    rng = torch.Generator(device=g.spatial_masks.device)
    rng.manual_seed(seed)
    g._prune_rng = rng
    return g


def test_matched_retention_across_criteria():
    masks_by_crit = {}
    for crit in ("taylor", "magnitude", "random"):
        g = _make_graph(seed=42)
        g.use_taylor_prune = True
        g.prune_criterion = crit
        g.taylor_prune_ratio = 0.1
        # Simulate two pruning steps matching iterations 2 & 4 (every=2, num_iterations=5)
        g.update_masks(0.1)
        g.update_masks(0.1)
        s_ret = float((g.spatial_masks > 0).sum().item() / g.spatial_masks.numel())
        t_ret = float((g.temporal_masks > 0).sum().item() / g.temporal_masks.numel())
        assert abs(s_ret - 0.64) < 1e-6, f"{crit} spatial retention {s_ret} != 0.64"
        assert abs(t_ret - 0.84) < 1e-6, f"{crit} temporal retention {t_ret} != 0.84"
        masks_by_crit[crit] = (g.spatial_masks.clone(), g.temporal_masks.clone())

    assert not torch.equal(masks_by_crit["taylor"][0], masks_by_crit["magnitude"][0])
    assert not torch.equal(masks_by_crit["taylor"][0], masks_by_crit["random"][0])


def test_random_criterion_reproducible_with_seed():
    g1 = _make_graph(seed=123)
    g1.prune_criterion = "random"
    g1.update_masks(0.1)

    g2 = _make_graph(seed=123)
    g2.prune_criterion = "random"
    g2.update_masks(0.1)

    assert torch.equal(g1.spatial_masks, g2.spatial_masks)
    assert torch.equal(g1.temporal_masks, g2.temporal_masks)


def test_configure_taylor_prune_sets_criterion_and_schedule():
    g = _make_graph(seed=42)
    args = SimpleNamespace(taylor_prune=False, prune_criterion="magnitude", seed=42, imp_per_iterations=5, pruning_rate=0.25)
    configure_taylor_prune(g, args, "aime")
    assert g.use_taylor_prune is True
    assert g.prune_criterion == "magnitude"
    assert args.imp_per_iterations == 2
    assert abs(args.pruning_rate - 0.1) < 1e-9
    assert getattr(g, "_prune_rng", None) is not None
