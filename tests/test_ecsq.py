"""Tests of mpq/entropy_code.py and mpq/ecsq.py (track B, H9).

Mutants that make these tests fail (runs recorded in tests/MUTANTS.md):
- M-B1 canonical_codes: `code += 1` -> `code += 2` (corrupted code table): test_roundtrip* fail.
- M-B2 decode ignores the index (every block starts at bit 0): test_roundtrip_blocks fails.
- M-B3 rate_bits leaves out the code table: test_rate_counted_equals_encoded fails.
- M-B4 huffman_lengths returns a fixed length for every symbol: test_rate_vs_entropy fails.
- M-B5 ecsq_quantize ignores the dead-zone offset (truncation): test_ecsq_fine_step fails.
- M-B6 rtn_size_bits leaves out the scales: test_rtn_bpw_formula fails.
- M-B7 ecsq_steps ignores c: test_ecsq_monotone fails.
- M-B8 Q4_K port: dmin not subtracted in the reconstruction: test_kquant_matches_gguf fails.
- M-B9 encode_positions stores gaps without the -1: test_positions_roundtrip fails.
- M-B10 ecsq_study.dist computes the weighted error of W against itself: test_study_weighted_path fails.
test_corrupted_table_detected shows the round-trip check itself can fail on a corrupted table.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

from mpq import ecsq
from mpq import entropy_code as ec

GGUF_COMP = Path(__file__).resolve().parents[2] / "gguf-compression"


def laplace_codes(n, scale, seed=0):
    rng = np.random.default_rng(seed)
    return np.rint(rng.laplace(0, scale, n)).astype(np.int64)


def weights(shape=(64, 512), seed=1):
    rng = np.random.default_rng(seed)
    W = rng.standard_t(5, shape).astype(np.float32) * 0.02
    W[3, 7] = 0.5  # one outlier
    return W


@pytest.mark.parametrize(
    "block,form",
    [(64, "idx8"), (64, "fixed"), (256, "idx8"), (256, "fixed"), (None, None)],
)
def test_roundtrip_blocks(block, form):
    q = laplace_codes(
        100_003 if block else 3001, 6.0
    )  # no index: one sequential block (slow), so fewer symbols
    enc = ec.encode(q, block=block, form=form)
    assert np.array_equal(ec.decode(enc), q)


def test_roundtrip_escapes_and_edge_alphabets():
    # long codes in some blocks force idx8 escapes (block lengths spanning >= 255 bits)
    q = np.zeros(64 * 40, np.int64)
    q[64 * 5 : 64 * 6] = np.arange(64) + 1000
    enc = ec.encode(q, block=64, form="idx8")
    assert enc.index["escapes"], "expected at least one escape"
    assert np.array_equal(ec.decode(enc), q)
    one = np.full(1000, -7, np.int64)  # a one-symbol alphabet
    assert np.array_equal(ec.decode(ec.encode(one, block=64)), one)


def test_corrupted_table_detected():
    q = laplace_codes(20_000, 4.0)
    enc = ec.encode(q, block=64)
    L = enc.lengths.copy()
    a = int(np.argmax(L))
    b = int(np.argmin(np.where(L > 0, L, 99)))
    L[a], L[b] = L[b], L[a]
    enc.lengths = L
    assert not np.array_equal(ec.decode(enc), q)


def test_rate_counted_equals_encoded():
    q = laplace_codes(50_000, 3.0)
    for block in (64, 256, None):
        r = ec.rate_bits(q, block=block)
        s = ec.encode(q, block=block).size_bits()
        assert r["total"] == s["total"], (block, r, s)
        assert s["table"] == ec.HEADER_BITS + ec.LEN_BITS * (q.max() - q.min() + 1)


def test_rate_vs_entropy():
    """Huffman stream >= entropy, and above it by less than p_max + 0.086 bit/symbol
    (Gallager's bound on Huffman redundancy, p_max = largest symbol probability; plus 8
    bits of byte padding), for Laplacian codes at 2-6 bits of entropy (1M symbols)."""
    for scale in (0.8, 3.0, 12.0):
        q = laplace_codes(1_000_000, scale, seed=2)
        r = ec.rate_bits(q, block=256)
        h = r["entropy"] / q.size
        s = r["stream"] / q.size
        assert 1.5 < h < 7
        assert s >= h
        _, counts, _ = ec.table_for(q)
        pmax = counts.max() / counts.sum()
        assert s - h < pmax + 0.086 + 8 / q.size, (scale, h, s, pmax)
        assert r["total"] / q.size >= h


def test_index_offsets():
    rng = np.random.default_rng(3)
    bb = rng.integers(100, 140, 1000)
    bb[17] = 900  # escape in idx8 form
    want = np.concatenate([[0], np.cumsum(bb)[:-1]])
    for form in ("idx8", "fixed"):
        assert np.array_equal(ec.index_offsets(ec.build_index(bb, form)), want)


@pytest.mark.parametrize("mode", ["g128", "row", "tensor"])
def test_ecsq_fine_step(mode):
    """At a fine step the reconstruction is within step/2 of every weight (rounding, f=0.5)."""
    W = weights()
    for c in (2.0**-8, 2.0**-12):
        _q, R, _ = ecsq.ecsq_quantize(W, c, mode, 0.5)
        step = np.broadcast_to(
            ecsq.ecsq_steps(W, c, mode), (W.shape[0], W.shape[1] // 128, 128)
        ).reshape(W.shape)
        assert np.all(np.abs(W - R) <= step / 2 * (1 + 1e-5) + 1e-12)
    assert np.abs(W - R).max() < 1e-4
    assert np.allclose(R, W, rtol=0, atol=1e-4)


@pytest.mark.parametrize("mode", ["g128", "row", "tensor"])
@pytest.mark.parametrize("dz", [0.5, 0.35])
def test_ecsq_monotone(mode, dz):
    W = weights()
    d = [
        ecsq.mse(W, ecsq.ecsq_quantize(W, 2.0**e, mode, dz)[1])
        for e in np.arange(2, -7, -0.5)
    ]
    assert all(b < a for a, b in itertools.pairwise(d)), d


def test_ecsq_side_bits():
    W = weights()
    assert ecsq.ecsq_quantize(W, 0.5, "g128")[2] == 16 * W.size // 128
    assert ecsq.ecsq_quantize(W, 0.5, "row")[2] == 16 * W.shape[0]
    assert ecsq.ecsq_quantize(W, 0.5, "tensor")[2] == 16
    assert (
        ecsq.ecsq_quantize(W, 0.5, "g128", colw=np.ones(W.shape[1]))[2]
        == 16 * W.size // 128 + 16 * W.shape[1]
    )


def test_rtn_bpw_formula():
    W = weights((32, 1024))
    for b, want in {2: 2.140625, 3: 3.1484375, 4: 4.15625, 8: 8.1875}.items():
        R, f = ecsq.rtn_quantize(W, b)
        assert ecsq.rtn_size_bits(f) / W.size == want == ecsq.rtn_bpw(b)
        qmax = (1 << b) - 1
        assert f["q"].max() <= qmax and f["zero"].max() <= qmax
        # error bound: half a step per group (+ fp16 rounding of the scale)
        s = f["scale"].astype(np.float32)
        err = np.abs(W - R).reshape(-1, 128).max(1, keepdims=True)
        assert np.all(err <= s * 0.5 * (1 + 1e-3) + np.abs(W).max() * 2e-3)


def test_weighted_error_identity():
    W = weights()
    R = ecsq.ecsq_quantize(W, 0.5)[1]
    assert np.isclose(
        ecsq.weighted_error(W, R, np.eye(W.shape[1])), ecsq.mse(W, R), rtol=1e-5
    )
    D = np.diag(np.linspace(0.5, 2, W.shape[1]))
    d = W - R
    assert np.isclose(
        ecsq.weighted_error(W, R, D), float((d * d * np.diag(D)).mean()), rtol=1e-5
    )


def pack_q3k(f):
    """Q3_K block bytes (hmask 32, qs 64, scales 12, d 2) as in ggml quantize_row_q3_K_ref."""
    q = f["q"].astype(np.uint8)
    nb = len(q)
    out = np.zeros((nb, 110), np.uint8)
    hm = q > 3
    low = np.where(hm, q - 4, q)
    for j in range(256):
        out[:, j % 32] |= hm[:, j].astype(np.uint8) << (j // 32)
    for j in (0, 128):
        for k in range(4):
            out[:, 32 + j // 4 : 32 + j // 4 + 32] |= low[
                :, j + 32 * k : j + 32 * k + 32
            ] << (2 * k)
    sc = f["scales"].astype(np.uint8)
    s = np.zeros((nb, 12), np.uint8)
    for j in range(16):
        lv = sc[:, j]
        if j < 8:
            s[:, j] |= lv & 0xF
        else:
            s[:, j - 8] |= (lv & 0xF) << 4
        s[:, j % 4 + 8] |= (lv >> 4) << (2 * (j // 4))
    out[:, 96:108] = s
    out[:, 108:110] = f["d"].astype(np.float16).view(np.uint8).reshape(nb, 2)
    return out


@pytest.mark.parametrize("kind", ["Q3_K", "Q4_K", "Q5_K", "Q6_K"])
def test_kquant_matches_gguf(kind):
    """Our fields packed into ggml's block layout and dequantized by the gguf package (an
    independent dequantizer) give our reconstruction exactly."""
    gq = pytest.importorskip("gguf.quants")
    W = weights((16, 1024), seed=4).reshape(-1)
    rec, f = ecsq.KQUANT[kind](W)
    if kind == "Q3_K":
        raw = pack_q3k(f)
    else:
        if not (GGUF_COMP / "kquants.py").exists():
            pytest.skip(
                "SKIP: gguf-compression/kquants.py not found (sibling repo needed for the packers)"
            )
        sys.path.insert(0, str(GGUF_COMP))
        import kquants

        raw = kquants.PACK[kind](f)
    raw = np.asarray(raw, np.uint8).reshape(-1)
    assert raw.size == W.size // 256 * ecsq.KQ_BYTES[kind]
    ref = gq.dequantize(raw, getattr(gq.GGMLQuantizationType, kind)).reshape(-1)
    assert np.array_equal(ref, rec)
    # and the quantizer is a real quantizer: error well under the weights' spread
    assert ecsq.mse(W, rec) < 0.05 * float((W * W).mean())


def test_positions_roundtrip():
    rng = np.random.default_rng(5)
    for pos in (
        np.sort(rng.choice(2_000_000, 4000, replace=False)),
        np.array([0]),
        np.array([3, 4, 5, 9000]),
        np.arange(100, 400),
        np.array([2**33 + 1]),
    ):
        e = ec.encode_positions(pos)
        assert np.array_equal(ec.decode_positions(e), pos)
    # a random mask costs about log2 C(n, k): within 3% here
    pos = np.sort(rng.choice(2_000_000, 20000, replace=False))
    b = ec.encode_positions(pos).size_bits()
    assert (
        ec.log2_binomial(2_000_000, 20000)
        <= b
        < 1.03 * ec.log2_binomial(2_000_000, 20000)
    )


def test_study_weighted_path():
    """The weighted run's code path (pending real H): with H = I the weighted error equals
    the MSE at every point, and the column-factor variant (all factors 1) equals g128."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ecsq_study

    W = weights((16, 256), seed=6)
    res = ecsq_study.measure_matrix(W, np.eye(256, dtype=np.float32), verify=True)
    assert res["verify"]["roundtrip_equal"]
    for p in res["ecsq"] + res["rtn"] + res["kquant"]:
        assert np.isclose(p["wd"], p["mse"], rtol=1e-4)
    g = {p["log2c"]: p["mse"] for p in res["ecsq"] if p["mode"] == "g128"}
    cw = {p["log2c"]: p["mse"] for p in res["ecsq"] if p["mode"] == "g128+colw"}
    assert g.keys() == cw.keys() and all(np.isclose(g[k], cw[k]) for k in g)
