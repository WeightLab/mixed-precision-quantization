"""Second pass: state-dict order, bg3 noise vs bias, additive-model ceiling with bg16 costs, extrapolation check."""
import json, re, sys, collections
import numpy as np
from scipy.stats import spearmanr

REPO = "~/proj3cts/compression/mixed-precision-quantization"
sys.path.insert(0, REPO)
from mpq import alloc

D = REPO + "/results/rtx3090/session_a/"
PX = REPO + "/results/devbox/proxies/qwen3-0.6b-base/"
E = {}
for line in open(D + "evals.jsonl"):
    r = json.loads(line); E[r["key"]] = r
def m(k, d): return E[k]["domains"][d]["mean_kl"]
def seq(k, d): return np.asarray(E[k]["domains"][d]["kl_seq"])
def mk(k, doms): return float(np.mean([m(k, d) for d in doms]))
FULL, PROBE = ("E1", "E2"), ("C1p", "C2")
TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# state-dict order
lin = [f"model.layers.{l}.{'self_attn' if t in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'}.{t}" for l in range(28) for t in TYPES]
assert all(f"s2/bg16/{x}/3" in E for x in lin)
par = json.load(open(PX + "params_none.json")); n = np.array([par[x]["params"] for x in lin], float)
S4 = json.load(open(D + "s4_allocations.json"))

def single(bg, b, x, d=None):
    doms = [d] if d else PROBE
    return float(np.mean([m(f"s2/{bg}/{x}/{b}", dd) - m(f"s2/{bg}", dd) for dd in doms]))
def vec(bg, b, d=None): return np.array([single(bg, b, x, d) for x in lin])
def se_vec(bg, b):
    out = []
    for x in lin:
        diffs = np.concatenate([seq(f"s2/{bg}/{x}/{b}", d) - seq(f"s2/{bg}", d) for d in PROBE])
        out.append(diffs.std(ddof=1) / np.sqrt(len(diffs)))
    return np.array(out)

# cost tables as session_a.cost_table
def cost_table(bg, tiers):
    out = np.zeros((len(lin), len(tiers)))
    meas = {b: vec(bg, b) for b in ((2, 3, 4) if bg == "bg16" else (2, 4, 8))}
    for i in range(len(lin)):
        if bg == "bg16":
            known = {2: meas[2][i], 3: meas[3][i], 4: meas[4][i], 16: 0.0}
        else:
            known = {2: meas[2][i], 3: 0.0, 4: meas[4][i], 8: meas[8][i]}
            known[16] = known[8] - (known[4] - known[8]) / 255.0
        for j, b in enumerate(tiers):
            if b in known: out[i, j] = known[b]; continue
            w = max(k for k in known if k < b and k != 16)
            out[i, j] = known[16] + (known[w] - known[16]) * 4.0 ** (-(b - w))
    return out

print("== order check: recompute objective of recorded allocations in state-dict order")
for rk, bg, tiers in [("s4/B3/bg16/t8-4-2", "bg16", (8, 4, 2)), ("s4/B4/bg16/t6-4-3", "bg16", (6, 4, 3)), ("s4/B4/bg3/t6-4-3", "bg3", (6, 4, 3))]:
    bits = np.array(S4[rk]["bits"]); T = cost_table(bg, tiers)
    obj = sum(T[i, tiers.index(b)] for i, b in enumerate(bits))
    print(f"{rk}: recomputed {obj:.4f} recorded {S4[rk]['objective']:.4f}")

print("\n== by-type / by-layer composition of key allocations (state-dict order)")
for rk in ["s4/B3/bg3/t8-4-2", "s4/B3/bg16/t8-4-2", "s4/B3/continuous", "s4/B4/bg16/t6-4-3", "s4/B4/bg16/t8-4-3", "s4/B4/bg3/t6-4-3", "s4/B4/continuous"]:
    bits = np.array(S4[rk]["bits"])
    lo = min(bits); hi = max(bits)
    bt_lo = collections.Counter(x.rsplit(".", 1)[1] for x, b in zip(lin, bits) if b == lo)
    bt_hi = collections.Counter(x.rsplit(".", 1)[1] for x, b in zip(lin, bits) if b == hi)
    lay_hi = sorted(int(x.split(".")[2]) for x, b in zip(lin, bits) if b == hi)
    print(f"{rk:22s} lowest {lo}: {dict(bt_lo)} | highest {hi}: {dict(bt_hi)} layers {lay_hi}")

print("\n== bg3 non-monotone: noise or bias?")
for b, sign in ((4, 1), (8, 1), (2, -1)):
    v = vec("bg3", b); se = se_vec("bg3", b)
    wrong = sign * v > 0
    print(f"bg3 b{b}: wrong-sign {wrong.sum()}; of those |dKL|>2SE {int((wrong & (np.abs(v) > 2*se)).sum())}, >3SE {int((wrong & (np.abs(v) > 3*se)).sum())}; median SE {np.median(se):.4g}")
v16 = vec("bg16", 4); se16 = se_vec("bg16", 4)
print(f"bg16 b4: median SE {np.median(se16):.4g}, median dKL/SE {np.median(v16/se16):.1f}; bg3 b4 median |dKL|/SE {np.median(np.abs(vec('bg3',4))/se_vec('bg3',4)):.1f}")

print("\n== 8-bit extrapolation check (bg16 rule: cost8 = cost4/256)")
pred8 = vec("bg16", 4).sum() / 256
meas8 = mk("s1/uniform8@probe", PROBE) - mk("s2/bg16", PROBE)
print(f"uniform8 probe dKL measured {meas8:.5g}; sum of extrapolated 8-bit singles {pred8:.5g}; measured/extrapolated {meas8/pred8:.2f}")
# the same rule 3->4 (measured both): cost4 vs cost3/4
r34 = vec("bg16", 4) / (vec("bg16", 3) / 4)
r23 = vec("bg16", 3) / (vec("bg16", 2) / 4)
print(f"rule check on measured widths: cost4/(cost3/4) median {np.median(r34):.2f} (IQR {np.percentile(r34,25):.2f}-{np.percentile(r34,75):.2f}); cost3/(cost2/4) median {np.median(r23):.2f}")

print("\n== s5 rest4 predicted (additive, bg16 singles) vs measured")
top = json.load(open(D + "s5_top.json"))["top"]
idx = [lin.index(x) for x in top]
for b in (4, 3):
    v = vec("bg16", b); share = v[idx].sum() / v.sum()
    pred_ratio = 1 - share  # KL(top at 16, rest b) / KL(uniform b) under additivity, ignoring emb
    meas = [m(f"s5/rest{b}/top_bf16", d) / m(f"s1/uniform{b}", d) for d in ("E1", "E2")]
    print(f"rest{b}: top-9 share of sum singles {share:.3f} -> predicted ratio {pred_ratio:.3f}; measured E1 {meas[0]:.3f} E2 {meas[1]:.3f}")

print("\n== additive-model ceiling with bg16 costs (MILP; estimate, extrapolated 5/6/8-bit costs)")
n_lin = n.sum()
u_pred = {3: vec("bg16", 3).sum(), 4: vec("bg16", 4).sum()}
u_meas_probe = {3: mk("s1/uniform3@probe", PROBE) - mk("s2/bg16", PROBE), 4: mk("s1/uniform4@probe", PROBE) - mk("s2/bg16", PROBE)}
for B in (3, 4):
    budget = n_lin * (B + (16 + B) / 128)
    for tiers in [(8, 4, 2), (8, 4, 3), (6, 4, 3), (5, 4, 3), (8, 6, 5, 4, 3), (4, 3, 2), (5, 4, 3, 2), (8, 6, 5, 4, 3, 2), (16, 4, 3), (16, 4, 3, 2), (16, 8, 4, 3, 2)]:
        T = cost_table("bg16", tiers); C = alloc.size_table(n, tiers)
        try:
            a = alloc.allocate(T, C, budget, tiers, method="milp")
        except alloc.Infeasible as e:
            print(f"B{B} {tiers}: infeasible"); continue
        cnt = dict(sorted(collections.Counter(a.bits.tolist()).items()))
        print(f"B{B} {str(tiers):24s} obj {a.objective:.4f} obj/sum-singles(uniform) {a.objective/u_pred[B]:.3f} obj/measured-uniform-probe {a.objective/u_meas_probe[B]:.3f} counts {cnt}")

print("\n== sensitivity of the B4 {6,4,3} prediction to the 6-bit cost")
bits = np.array(S4["s4/B4/bg16/t6-4-3"]["bits"])
c3, c4 = vec("bg16", 3), vec("bg16", 4)
loss3 = (c3 - c4)[bits == 3].sum()
gain6_est = (c4 * (1 - 1 / 16))[bits == 6].sum()
gain6_x4 = (c4 * (1 - 4 / 16))[bits == 6].sum()
print(f"21 matrices to 3 bits: predicted extra cost {loss3:.4f}; 13 matrices to 6 bits: predicted gain {gain6_est:.4f} (rule), {gain6_x4:.4f} if 6-bit cost were 4x the rule; uniform4 sum {c4.sum():.4f}")
print(f"net predicted ratio: rule {(c4.sum()+loss3-gain6_est)/c4.sum():.3f}; 4x {(c4.sum()+loss3-gain6_x4)/c4.sum():.3f}")

print("\n== superadditivity vs total damage (measured/sum singles, bg16)")
pts = []
for k, r in E.items():
    mm = re.match(r"^s2/add/(pair|set10)(\d+)/(\d+)$", k)
    if not mm: continue
    b = int(mm.group(3)); meas = mk(k, PROBE) - mk("s2/bg16", PROBE); pred = sum(single("bg16", b, x) for x in r["members"])
    pts.append((pred, meas / pred, f"{mm.group(1)}{b}"))
for b in (2, 3, 4):
    meas = mk(f"s1/uniform{b}@probe", PROBE) - mk("s2/bg16", PROBE); pred = vec("bg16", b).sum(); pts.append((pred, meas / pred, f"uniform{b}"))
pts.sort()
for lo, hi in ((0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 3), (3, 100)):
    sel = [p for p in pts if lo <= p[0] < hi]
    if sel: print(f"sum singles in [{lo},{hi}): n {len(sel)} ratio median {np.median([p[1] for p in sel]):.3f} max {max(p[1] for p in sel):.3f} ({collections.Counter(p[2] for p in sel)})")

print("\n== decile 9 share and per-weight cost of 2-bit units vs 4-bit (probe)")
u4p = mk("s1/uniform4@probe", PROBE); b16 = mk("s2/bg16", PROBE)
for kind in ("row", "col", "hidden"):
    dk = np.array([mk(f"s3/{kind}/decile{i}", PROBE) - b16 for i in range(10)])
    print(f"{kind}: decile9 {dk[9]:.3f} = {dk[9]/dk.sum():.2f} of sum of deciles; decile0 per 10% of weights vs uniform4 per 100%: {dk[0]/(u4p-b16):.3f} -> per-weight cost ratio {10*dk[0]/(u4p-b16):.1f}x")

print("\n== domain asymmetry: singles C1p vs C2 totals")
for b in (3, 4):
    print(f"b{b}: sum singles C1p {vec('bg16', b, 'C1p').sum():.4f} C2 {vec('bg16', b, 'C2').sum():.4f}")
