import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import AgentDropout.agents  # noqa: F401
import AgentDropout.prompt  # noqa: F401
from AgentDropout.graph.graph import Graph
from AgentDropout.graph.message_compression.seasc import resolve_role_description
from experiments.run_aime import load_frozen_masks_into_graph, _export_final_masks


def test_aime_tool_roles_have_descriptions():
    for role in ("Independent Solver", "Code Execution Specialist", "Synthesis Verifier"):
        desc = resolve_role_description(role)
        assert len(desc) > 25, f"Missing rich description for {role}: {desc}"


def test_load_frozen_masks_from_json_and_log(tmp_path):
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
    s_mask = [0.0, 1.0, 1.0, 0.0, 1.0] * 5
    t_mask = [1.0, 0.0, 1.0, 1.0, 0.0] * 5

    # Test JSON load
    jf = tmp_path / "frozen.json"
    jf.write_text(json.dumps({"summary": {"final_masks": {"spatial_masks": s_mask, "temporal_masks": t_mask}}}), encoding="utf-8")
    info = load_frozen_masks_into_graph(g, str(jf))
    assert info["spatial_kept"] == 15
    assert info["temporal_kept"] == 15
    assert g.optimized_spatial is False
    assert g.optimized_temporal is False
    exp = _export_final_masks(g)
    assert exp["spatial_masks"] == s_mask

    # Test log load
    lf = tmp_path / "train.log"
    lf.write_text(
        "Final spatial masks: Parameter containing:\ntensor([0., 1., 0., 1., 1., 1., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0.])\n"
        "Final temporal masks: Parameter containing:\ntensor([1., 1., 0., 0., 0., 1., 0., 1., 0., 0., 0., 1., 1., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0., 1., 1.])\n",
        encoding="utf-8",
    )
    info2 = load_frozen_masks_into_graph(g, str(lf))
    assert info2["spatial_kept"] == 9
    assert info2["temporal_kept"] == 10
