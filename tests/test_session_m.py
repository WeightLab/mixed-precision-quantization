"""Tests of scripts/prep_m.py, scripts/session_m.py, scripts/long_ctx.py (no model, no llama.cpp).

Mutants (tests/MUTANTS.md, M-M1..M-M4, M-M8):
- M-M1: ``prep_m.jobs`` gives the default-embedding files a q8_0 embedding; test_prep_jobs fails.
- M-M2: ``session_m.gguf_plan`` drops the arm's embedding file; test_gguf_plan fails.
- M-M3: ``session_m.ref_plans`` gives the stock files the RTN 8 embedding; test_ref_plans fails.
- M-M4: ``long_ctx.parse_files`` accepts a repeated key; test_parse_files fails.
- M-M8: ``session_m.gguf_plan`` keeps only the first of ``--arms``; test_gguf_plan fails.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import long_ctx
import prep_m
import session_m as sm


def test_prep_jobs():
    j = {n: (t, pure, q8) for n, t, pure, q8 in prep_m.jobs()}
    assert j["Q4_K_S-imat-pure"] == ("Q4_K_S", True, True) and j["Q6_K-imat-pure"] == ("Q6_K", True, True)
    assert j["Q4_K_M-imat-defemb"] == ("Q4_K_M", False, False) and j["Q6_K-imat-defemb"] == ("Q6_K", False, False)
    assert len(j) == 6


def test_gguf_plan(tmp_path):
    P = {"arms": {sm.ARM: {"tiers": [60, 50], "embedding_tier": 50, "bpw": 5.0, "same_as": None, "exact_bits": 16}}}
    G = sm.gguf_plan(P, tmp_path / "w", tmp_path / "a")
    v = G["arms"][sm.M_KEY]
    assert v["tiers"] == [60, 50] and v["embedding_tier"] == 50 and "same_as" not in v
    assert v["embedding_file"] == str(tmp_path / "w" / "emb" / "50" / f"{sm.sl.EMB}.npy")
    assert P["arms"][sm.ARM]["same_as"] is None  # not modified in place
    P["arms"]["x"] = {"tiers": [80], "embedding_tier": 80, "bpw": 8.5, "same_as": "y"}
    G2 = sm.gguf_plan(P, tmp_path / "w", tmp_path / "a", (sm.ARM, "x"))
    assert set(G2["arms"]) == {sm.M_KEY, "m/x"} and G2["arms"]["m/x"]["tiers"] == [80]
    assert G2["arms"]["m/x"]["embedding_file"] == str(tmp_path / "a" / "Q8_0" / f"{sm.sl.EMB}.npy")


def test_ref_plans(tmp_path):
    p = sm.ref_plans(["a"], tmp_path)
    key = sm.sl.ref_key("Q4_K_M-imat-defemb")
    assert p[key]["a"]["file"] == str(tmp_path / "Q4_K_M-imat-defemb" / "a.npy")
    assert p[key][sm.sl.EMB]["file"] == str(tmp_path / "Q4_K_M-imat-defemb" / f"{sm.sl.EMB}.npy")
    assert len(p) == 3


def test_parse_files():
    assert long_ctx.parse_files(["a=x.gguf", "b/c=y.gguf"]) == {"a": "x.gguf", "b/c": "y.gguf"}
    for bad in (["a"], ["=x"], ["a="], ["a=x", "a=y"]):
        try:
            long_ctx.parse_files(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
