"""Tests of scripts/placement_tiers.py (no model): layer types and the mixes read from the layout, the jobs, the
splice on synthetic GGUFs, and the plan on synthetic KLD logs (every arm at least as good as its mix in the model).

Mutants (tests/MUTANTS.md, M-PT1..M-PT5):
- M-PT1: ``tensor_types`` puts attn_q (not attn_v) at Q6_K in a "+" layer; test_mix_types fails.
- M-PT2: ``splice`` ignores the unit (writes every layer); test_splice fails.
- M-PT3: ``Costs.time`` ignores the side (CPU rate everywhere); test_plan_arms_beat_refs fails.
- M-PT4: ``read_costs`` takes the tuned increase from the untuned log; test_read_costs fails.
- M-PT5: ``jobs`` splices before the tuned files exist (tuning after the costs); test_jobs_order fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import placement_step2 as p2
import placement_tiers as pt

LAYOUT = json.loads(pt.LAYOUT.read_text())


def test_layer_types_roundtrip():
    for t in pt.LTYPES:
        assert pt.layer_type(pt.tensor_types(t)) == t
    with pytest.raises(ValueError):
        pt.layer_type(dict.fromkeys(pt.LINEARS, "Q5_K") | {"attn_q": "Q6_K"})


def test_mix_types():
    t4, e4 = pt.mix_types(LAYOUT, "aq_Q4_K_M-C3")
    plus = {u for u, t in t4.items() if t == "Q4_K+"}
    assert e4 == "Q4_K" and t4["output"] == "Q6_K"
    assert {0, 1, 2, 27} <= {int(u.split(".")[1]) for u in plus} and 3 not in {
        int(u.split(".")[1]) for u in plus
    }
    assert set(t4.values()) == {"Q4_K", "Q4_K+", "Q6_K"}
    t6, e6 = pt.mix_types(LAYOUT, "aq_Q6_K-C3")
    assert set(t6.values()) == {"Q6_K"} and e6 == "Q6_K"
    # bytes of the mix's layers from the costs model equal the file's tensor bytes
    c = pt.Costs(LAYOUT, p2.load_rates())
    ts = LAYOUT["files"]["aq_Q4_K_M-C3"]
    for u in pt.LAYERS:
        assert c.bytes(u, t4[u]) == pytest.approx(
            sum(ts[f"{u}.{lin}.weight"][2] for lin in pt.LINEARS)
        )


def test_jobs_order(tmp_path):
    j = pt.jobs(tmp_path)
    made, tuned = set(), set()
    for i, x in enumerate(j):
        kind, *a = x.split()
        if kind == "pquant":
            made.add(a[0])
            assert (tmp_path / a[3]).exists()
        if kind == "qatgguf":
            tuned.add(a[0])
        if kind in ("kld", "splice"):
            assert a[0] in made, x
        if kind == "splice":
            assert {f"pt_u_{t}-tuned" for t in pt.TUNED} <= tuned
            assert j[i + 1] == f"kld {a[0]} C1p t" and j[i - 1] == f"kld {a[0]} C1p"
    n_sens = sum(x.startswith("splice ") for x in j)
    assert n_sens == pt.N_LAYER * (len(pt.LTYPES) - 1)
    # the types file of one cost job: only that layer below Q8_0
    lines = (tmp_path / "s_blk5_Q4_Kp.types.txt").read_text().split()
    assert sum(not ln.endswith("=q8_0") for ln in lines) == 7
    assert (
        "^blk\\.5\\.attn_v\\.weight$=q6_k" in lines
        and "^blk\\.5\\.attn_q\\.weight$=q4_k" in lines
    )


def write_gguf(p: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    import gguf

    w = gguf.GGUFWriter(str(p), "qwen3")
    for name, (ty, data) in tensors.items():
        qt = gguf.GGMLQuantizationType[ty]
        w.add_tensor(name, data, raw_dtype=qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def blocks(ty: str, rows: int, seed: int) -> np.ndarray:
    import gguf

    bs, ts = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[ty]]
    return np.random.default_rng(seed).integers(
        0, 255, (rows, 256 // bs * ts), dtype=np.uint8
    )


def test_splice(tmp_path):
    names = {
        "blk.0.attn_q.weight": "Q4_K",
        "blk.0.attn_v.weight": "Q6_K",
        "blk.0.attn_k.weight": "Q8_0",
        "blk.1.attn_q.weight": "Q4_K",
    }
    plain = {n: (ty, blocks(ty, 4, k)) for k, (n, ty) in enumerate(names.items())}
    tuned = {n: (ty, blocks(ty, 4, 100 + k)) for k, (n, ty) in enumerate(names.items())}
    for ty in ("Q4_K", "Q6_K"):
        write_gguf(
            tmp_path / f"aq_pt_u_{ty}.gguf",
            {n: v for n, v in plain.items() if v[0] == ty},
        )
        write_gguf(
            tmp_path / f"aq_pt_u_{ty}-tuned.gguf",
            {n: v for n, v in tuned.items() if v[0] == ty},
        )
    target = dict(plain)
    target["blk.0.attn_v.weight"] = (
        "Q6_K",
        blocks("Q6_K", 4, 7),
    )  # differs from the plain file
    write_gguf(tmp_path / "aq_x.gguf", target)
    rec = pt.splice(tmp_path, "x", "blk.0")
    assert rec["written"] == 2 and rec["equal_before"] == 1
    assert rec["differ_before"] == ["blk.0.attn_v.weight"]
    import gguf

    got = {
        t.name: np.asarray(t.data)
        for t in gguf.GGUFReader(str(tmp_path / "aq_x.gguf")).tensors
    }
    assert np.array_equal(got["blk.0.attn_q.weight"], tuned["blk.0.attn_q.weight"][1])
    assert np.array_equal(got["blk.0.attn_v.weight"], tuned["blk.0.attn_v.weight"][1])
    assert np.array_equal(got["blk.1.attn_q.weight"], plain["blk.1.attn_q.weight"][1])
    assert np.array_equal(got["blk.0.attn_k.weight"], plain["blk.0.attn_k.weight"][1])


def write_costs(d: Path, seed: int = 0) -> dict:
    """Synthetic KLD logs: the all-Q8_0 base, an increase per (unit, type) growing as the type gets lower, the tuned
    ones 0.6 of them, layer 2 large."""
    rng = np.random.default_rng(seed)
    base = 0.003
    lvl = {"Q6_K": 1, "Q5_K+": 2, "Q5_K": 3, "Q4_K+": 4, "Q4_K": 6}
    truth = {}

    def w(name, v):
        (d / f"kld_{name}.log").write_text(f"Mean    KLD:   {v:.9f} ±   0.000010\n")

    w("pt_u_Q8_0_C1p", base)
    w("pt_u_Q8_0_C1p_r2", base)
    for u in pt.LAYERS:
        s = (40 if u == "blk.2" else 1) * rng.uniform(0.5, 1.5) * 1e-4
        for t in pt.LTYPES[1:]:
            n = f"s_{u.replace('.', '')}_{pt.tag(t)}"
            truth[(u, t)] = s * lvl[t]
            w(f"{n}_C1p", base + s * lvl[t])
            w(f"{n}_C1p_t", base + 0.6 * s * lvl[t])
    for t, v in zip(pt.OTYPES[1:], (2e-4, 5e-4, 1.2e-3), strict=True):
        w(f"s_output_{t}_C1p", base + v)
    for t, v in zip(pt.ETYPES, (1e-5, 3e-5, 1e-4), strict=True):
        w(f"s_embd_{t}_C1p", base + v)
    return truth


def test_read_costs(tmp_path):
    truth = write_costs(tmp_path)
    cs = pt.read_costs(tmp_path)
    assert cs["base"] == pytest.approx(0.003)
    k = ("blk.2", "Q4_K+")
    assert cs["delta"]["imat"][k] == pytest.approx(truth[k], abs=1e-8)
    assert cs["delta"]["tuned"][k] == pytest.approx(0.6 * truth[k], abs=1e-8)
    assert cs["delta"]["tuned"][("output", "Q5_K")] == pytest.approx(5e-4, abs=1e-8)
    assert cs["embd"]["Q4_K"] == pytest.approx(1e-4, abs=1e-8)


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    d = tmp_path_factory.mktemp("costs")
    write_costs(d)
    return d, pt.plan(d, d / "plan")


def test_plan_arms_beat_refs(planned):
    tmp_path, res = planned
    c = pt.Costs(LAYOUT, p2.load_rates())
    for name, a in res["arms"].items():
        gpu = pt.ngl_gpu_units(a["ngl"])
        assert a["vram"] <= a["budget"] + 1
        assert a["time_ms"] == pytest.approx(pt.time_ms(c, a["types"], gpu))
        if name.startswith("ref_"):
            continue
        ref = res["arms"]["ref_" + name.split("_", 1)[1]]
        if name.startswith("eqtime"):
            assert (
                a["time_ms"] <= ref["time_ms"] + 1e-6
                and a["kld_pred"] <= ref["kld_pred"] + 1e-12
            )
        else:
            assert (
                a["kld_pred"] <= ref["kld_pred"] + 1e-9
                and a["time_ms"] <= ref["time_ms"] + 1e-6
            )
    # the ref's time from the rates: a GPU layer is cheaper than the same layer on the CPU
    r = res["arms"]["ref_imat_Q4_K_M_1.0GB"]
    assert r["ngl"] > res["arms"]["ref_imat_Q4_K_M_0.5GB"]["ngl"]
    assert r["time_ms"] < res["arms"]["ref_imat_Q4_K_M_0.5GB"]["time_ms"]
    # with layer 2 costly the eqtime arms protect it more than the Q4_K_M mix does
    a = res["arms"]["eqtime_imat_Q4_K_M_0.5GB"]
    assert pt.LTYPES.index(a["types"]["blk.2"]) < pt.LTYPES.index("Q4_K+")
    jobs = (tmp_path / "plan" / "jobs_pt2.txt").read_text().splitlines()
    assert sum(x.startswith("bench ") for x in jobs) == pt.ROUNDS * len(res["bench"])
    assert all(x.split()[1].startswith("pa_") for x in jobs if x.startswith("splice "))


def test_analyze(planned):
    tmp_path, res = planned
    ev, aq = tmp_path / "ev", tmp_path / "aq"
    ev.mkdir(), aq.mkdir()

    def w(d, f, t, v):
        (d / f"kld_{f}_{t}.log").write_text(f"Mean    KLD:   {v:.9f} ±   0.000010\n")

    for f in {a["file"] for a in res["arms"].values()}:
        for t in pt.EVAL:
            w(
                ev if f.startswith("pa_") else aq,
                f,
                t,
                0.02 if f.startswith("pa_") else 0.04,
            )
    for f, n, g in res["bench"]:
        for r in range(pt.ROUNDS):
            ts = 20.0 if f.startswith("pa_") else 25.0
            (ev / f"bench_{pt.bench_tag(f, g, n, r)}.jsonl").write_text(
                json.dumps({"samples_ts": [ts * (1 + r)] * 3}) + "\n"
            )
    out = pt.analyze(tmp_path / "plan" / "plan.json", ev, aq)
    row = out["rows"]["eqtime_tuned_Q5_K_M_1.0GB"]
    assert row["kld_over_ref"]["E2"] == pytest.approx(0.5)
    assert row["time_over_ref"] == pytest.approx(25.0 / 20.0)
    assert row["rounds"] == pt.ROUNDS


# Session PB: BF16 as a type (M-PT6: the BF16 decrease clipped to 0 like a quantized type's noise; M-PT7: bf16_rates
# takes the GPU rate from the -ngl time alone, without removing its CPU layers)


def write_bf16(d: Path, dec: dict[str, float]) -> None:
    for u in pt.UNITS:
        v = 0.003 - dec.get(u, 1e-6)
        n = f"s_{u.replace('.', '')}_BF16_C1p"
        (d / f"kld_{n}.log").write_text(f"Mean    KLD:   {v:.9f} ±   0.000010\n")


def test_bf16_rates(tmp_path):
    c = pt.Costs(LAYOUT, p2.load_rates())
    w_all = sum(n for u in pt.UNITS for n, _ in c.parts(u, "Q8_0")) / 1e9
    gpu = set(pt.ngl_gpu_units(pt.BF16_NGL))
    w_gpu = sum(n for u in gpu for n, _ in c.parts(u, "Q8_0")) / 1e9
    # this machine today: Q8_0 1.1x step 1's rates; BF16 CPU 2x and GPU 3x Q8_0's per weight
    truth = {
        "pt_u_Q8_0": {s: 1.1 * c.rates[("Q8_0", s)] for s in ("cpu", "gpu")},
        "pt_u_BF16": {
            "cpu": 2.2 * c.rates[("Q8_0", "cpu")],
            "gpu": 3.3 * c.rates[("Q8_0", "gpu")],
        },
    }
    for r in range(3):
        for f, rt in truth.items():
            t0 = rt["cpu"] * w_all
            tn = rt["cpu"] * (w_all - w_gpu) + rt["gpu"] * w_gpu
            for tag_, t in (("cpu", t0), (f"ngl{pt.BF16_NGL}", tn)):
                (tmp_path / f"bench_{f}_{tag_}_r{r}.jsonl").write_text(
                    json.dumps({"samples_ts": [1e3 / t] * 3}) + "\n"
                )
    res = pt.bf16_rates(tmp_path)
    assert res["cpu"] == pytest.approx(2 * c.rates[("Q8_0", "cpu")])
    assert res["gpu"] == pytest.approx(3 * c.rates[("Q8_0", "gpu")])


def test_plan_bf16(planned, tmp_path):
    d, _ = planned
    bf = tmp_path / "pb"
    bf.mkdir()
    # layer 5 at BF16 removes 2e-2 (more than most quantized layers add), everything else 1e-6: the eqtime arms pay its
    # time with lower types elsewhere
    write_bf16(bf, {"blk.5": 2e-2})
    c = pt.Costs(LAYOUT, p2.load_rates())
    rates = {
        "cpu": 1.88 * c.rates[("Q8_0", "cpu")],
        "gpu": 1.88 * c.rates[("Q8_0", "gpu")],
    }
    res = pt.plan(d, tmp_path / "plan3", bf16=(bf, rates))
    uses = {
        n: a
        for n, a in res["arms"].items()
        if not n.startswith("ref_") and "BF16" in a["types"].values()
    }
    assert uses, "no arm takes BF16 though the output's decrease is large"
    assert all(
        [u for u, t in a["types"].items() if t == "BF16"] == ["blk.5"]
        for a in uses.values()
    )
    assert any(n.startswith("eqtime") for n in uses)
    assert all(a["file"].startswith("pb_") for a in uses.values())
    jobs = (tmp_path / "plan3" / "jobs_pb2.txt").read_text().splitlines()
    files = {x.split()[1] for x in jobs if x.startswith("pquant ")}
    assert files == {a["file"] for a in uses.values()}
    for n, a in res["arms"].items():
        if not n.startswith("ref_") and n not in uses:
            assert a["file"] is None
    assert (
        tmp_path / "plan3" / f"{next(iter(uses.values()))['file']}.types.txt"
    ).exists()
