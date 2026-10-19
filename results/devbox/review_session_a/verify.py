"""Independent recomputation of session A numbers from evals.jsonl (not analysis.json)."""
import json, re, sys
import numpy as np
from scipy.stats import spearmanr

D = "results/rtx3090/session_a/"
PX = "results/devbox/proxies/qwen3-0.6b-base/"
E = {}
for line in open(D + "evals.jsonl"):
    r = json.loads(line); E[r["key"]] = r
print("n_evals", len(E))

# V14 sanity: mean_kl == mean(kl_seq)
bad = [k for k, r in E.items() for d, v in r["domains"].items() if abs(np.mean(v["kl_seq"]) - v["mean_kl"]) > 1e-12]
print("mean_kl != mean(kl_seq):", bad)

def m(k, d): return E[k]["domains"][d]["mean_kl"]
def seq(k, d): return np.asarray(E[k]["domains"][d]["kl_seq"])
def mk(k, doms): return float(np.mean([m(k, d) for d in doms]))
FULL, PROBE = ("E1", "E2"), ("C1p", "C2")

print("\n== V1 uniform arms (E1, E2, E3 | C1p, C2)")
for k in ["s1/emb8_only", "s1/uniform8", "s1/uniform4", "s1/uniform3", "s1/uniform2"]:
    p = k + "@probe" if k != "s1/emb8_only" else None
    print(f"{k:16s} E1 {m(k,'E1'):.5g} E2 {m(k,'E2'):.5g} E3 {m(k,'E3'):.5g}",
          f"| C1p {m(p,'C1p'):.5g} C2 {m(p,'C2'):.5g}" if p else "")
print("s2/bg16 probe", m("s2/bg16", "C1p"), m("s2/bg16", "C2"), " s2/bg3 probe", m("s2/bg3", "C1p"), m("s2/bg3", "C2"))
print("full/probe ratio uniform4 E1/C1p %.3f E2/C2 %.3f; uniform3 %.3f %.3f; uniform2 %.3f %.3f" % (
    m("s1/uniform4", "E1") / m("s1/uniform4@probe", "C1p"), m("s1/uniform4", "E2") / m("s1/uniform4@probe", "C2"),
    m("s1/uniform3", "E1") / m("s1/uniform3@probe", "C1p"), m("s1/uniform3", "E2") / m("s1/uniform3@probe", "C2"),
    m("s1/uniform2", "E1") / m("s1/uniform2@probe", "C1p"), m("s1/uniform2", "E2") / m("s1/uniform2@probe", "C2")))

def boot(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(a), size=(n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    return a.mean() / b.mean(), np.percentile(r, [2.5, 97.5])

print("\n== V2 allocation ratios vs uniform (plain + bootstrap for a sample), E1 E2 E3, weights per bits")
S4 = json.load(open(D + "s4_allocations.json"))
sample = {"s4/B4/bg16/t6-4-3/sens", "s4/B4/units/t8-4-2/sens", "s4/B3/bg3/t8-4-2/sens", "s4/B3/continuous", "s4/B4/k3"}
for k in sorted(E):
    if not k.startswith("s4/"): continue
    uni = "s1/uniform3" if k.split("/")[1] == "B3" else "s1/uniform4"
    rs = [m(k, d) / m(uni, d) for d in ("E1", "E2", "E3")]
    wpb = E[k]["plan"]["weights_per_bits"]; tot = sum(wpb.values())
    frac = {b: round(v / tot, 3) for b, v in sorted(wpb.items(), key=lambda x: int(x[0]))}
    extra = ""
    if k in sample:
        ci = [boot(seq(k, d), seq(uni, d)) for d in FULL]
        extra = " CI " + " ".join(f"{d}[{c[1][0]:.3f},{c[1][1]:.3f}]" for d, c in zip(FULL, ci))
    print(f"{k:32s} E1 {rs[0]:.3f} E2 {rs[1]:.3f} E3 {rs[2]:.3f} frac {frac}{extra}")

# ---- singles
SING = re.compile(r"^s2/(bg16|bg3)/(model\.layers\.\d+\.\w+\.\w+)/(\d+)$")
S = {}; SE = {}
for k, r in E.items():
    mm = SING.match(k)
    if not mm: continue
    bg, mat, b = mm.group(1), mm.group(2), int(mm.group(3))
    base = E[f"s2/{bg}"]
    dd = {d: m(k, d) - m(f"s2/{bg}", d) for d in PROBE}
    dd["mean"] = float(np.mean([dd[d] for d in PROBE]))
    diffs = np.concatenate([seq(k, d) - seq(f"s2/{bg}", d) for d in PROBE])
    S.setdefault((bg, b), {})[mat] = dd
    SE.setdefault((bg, b), {})[mat] = diffs.std(ddof=1) / np.sqrt(len(diffs))
lin = sorted(S[("bg16", 3)])
print("\nn matrices", len(lin))
par = json.load(open(PX + "params_none.json")); n = np.array([par[x]["params"] for x in lin], float)
def vec(bg, b, d="mean"): return np.array([S[(bg, b)][x][d] for x in lin])

print("\n== V3 monotonicity of singles")
for d in ("mean", "C1p", "C2"):
    b2, b3, b4 = vec("bg16", 2, d), vec("bg16", 3, d), vec("bg16", 4, d)
    print(f"bg16 [{d}] violations: b2<=b3 {int((b2<=b3).sum())}, b3<=b4 {int((b3<=b4).sum())}, b4<=0 {int((b4<=0).sum())}")
    c2, c4, c8 = vec("bg3", 2, d), vec("bg3", 4, d), vec("bg3", 8, d)
    print(f"bg3  [{d}] cost4>0 {int((c4>0).sum())}, cost8>0 {int((c8>0).sum())}, cost2<0 {int((c2<0).sum())}, cost8>cost4 {int((c8>c4).sum())}")
c4 = vec("bg3", 4); c4a, c4b = vec("bg3", 4, "C1p"), vec("bg3", 4, "C2")
print("bg3 cost4>0 on both domains:", int(((c4a > 0) & (c4b > 0)).sum()), " on mean only:", int((c4 > 0).sum()))
c2 = vec("bg3", 2); c2a, c2b = vec("bg3", 2, "C1p"), vec("bg3", 2, "C2")
print("bg3 cost2<0 on both domains:", int(((c2a < 0) & (c2b < 0)).sum()))

print("\n== V4 probe-set sampling noise of singles (paired SE over 32 sequences)")
for bg, bs in (("bg16", (2, 3, 4)), ("bg3", (2, 4, 8))):
    for b in bs:
        v = vec(bg, b); se = np.array([SE[(bg, b)][x] for x in lin])
        print(f"{bg} b{b}: median |dKL| {np.median(np.abs(v)):.4g}, median SE {np.median(se):.4g}, "
              f"frac |dKL|<2SE {np.mean(np.abs(v) < 2*se):.2f}, min dKL {v.min():.4g}, max {v.max():.4g}, sum {v.sum():.4g}")
# bg3 within-domain scatter: ratio C1p/C2 per single
for bg, b in (("bg16", 3), ("bg3", 4), ("bg3", 2)):
    a_, b_ = vec(bg, b, "C1p"), vec(bg, b, "C2")
    print(f"{bg} b{b}: Spearman C1p vs C2 {spearmanr(a_, b_).statistic:.3f}")

print("\n== V5 additivity recompute and ratio vs magnitude")
add = {}
for k, r in E.items():
    mm = re.match(r"^s2/add/(pair|set10)(\d+)/(\d+)$", k)
    if not mm: continue
    b = int(mm.group(3))
    meas = mk(k, PROBE) - mk("s2/bg16", PROBE)
    pred = sum(S[("bg16", b)][x]["mean"] for x in r["members"])
    add.setdefault((mm.group(1), b), []).append((meas, pred, meas / pred))
for g, v in sorted(add.items()):
    v = np.array(v)
    print(f"{g}: n {len(v)} ratio median {np.median(v[:,2]):.3f} min {v[:,2].min():.3f} max {v[:,2].max():.3f}; "
          f"sum-singles range {v[:,1].min():.3g}-{v[:,1].max():.3g}; Spearman(ratio, sum) {spearmanr(v[:,2], v[:,1]).statistic:.2f}")
allb2 = np.array(add[("pair", 2)] + add[("set10", 2)])
print("2-bit pairs+sets: Spearman(ratio, sum singles) %.2f; ratio at top-5 magnitudes %s" % (
    spearmanr(allb2[:, 2], allb2[:, 1]).statistic, np.round(allb2[np.argsort(-allb2[:, 1])[:5], 2], 3)))

print("\n== V6 additivity at full scale: uniform@probe - bg16 vs sum of bg16 singles")
for b in (2, 3, 4):
    meas = mk(f"s1/uniform{b}@probe", PROBE) - mk("s2/bg16", PROBE)
    pred = vec("bg16", b).sum()
    print(f"uniform{b}: measured probe dKL {meas:.4g}, sum singles {pred:.4g}, ratio {meas/pred:.3f}")
for b in (2, 4, 8):
    meas = mk(f"s1/uniform{b}@probe", PROBE) - mk("s2/bg3", PROBE)
    pred = vec("bg3", b).sum()
    print(f"bg3 -> uniform{b}: measured probe dKL {meas:.4g}, sum singles {pred:.4g}, ratio {meas/pred:.3f}")

print("\n== V6b predicted (objective, probe scale) vs measured (full E1E2 mean) for s4 arms")
bg16p, bg3p = mk("s2/bg16", PROBE), mk("s2/bg3", PROBE)
u4f, u3f = mk("s1/uniform4", FULL), mk("s1/uniform3", FULL)
u4p, u3p = mk("s1/uniform4@probe", PROBE), mk("s1/uniform3@probe", PROBE)
print(f"calibration: uniform4 full/probe {u4f/u4p:.3f}; uniform3 {u3f/u3p:.3f}")
for k in sorted(E):
    if not k.startswith("s4/"): continue
    rk = k.rsplit("/", 1)[0] if k.endswith("/sens") else k
    rec = S4.get(rk)
    if not isinstance(rec, dict): print(k, "no record", rec); continue
    obj = rec["objective"]; B = k.split("/")[1]
    bg = "bg3" if "/bg3/" in k or k.endswith(("k2", "k3", "k4", "continuous")) else "bg16"
    pred_probe = (bg3p if bg == "bg3" else bg16p) + obj
    up, uf = (u3p, u3f) if B == "B3" else (u4p, u4f)
    meas = mk(k, FULL)
    print(f"{k:32s} obj {obj:9.4f} pred_probe {pred_probe:8.4f} pred/uniform_probe {pred_probe/up:6.3f} | meas_full {meas:8.4f} meas/uniform_full {meas/uf:6.3f} | meas/pred {meas/pred_probe:5.2f} (uniform calib {uf/up:.2f})")

print("\n== V7 bits per matrix for key arms (count by width; 2-bit matrices by type)")
import collections
for rk in ["s4/B3/bg3/t8-4-2", "s4/B3/bg16/t8-4-2", "s4/B3/k2", "s4/B3/k3", "s4/B3/k4", "s4/B3/continuous",
           "s4/B4/bg16/t6-4-3", "s4/B4/bg16/t8-4-3", "s4/B4/bg16/t8-4-2", "s4/B4/bg3/t6-4-3", "s4/B4/bg3/t8-4-3", "s4/B4/bg3/t8-4-2",
           "s4/B4/k2", "s4/B4/k3", "s4/B4/k4", "s4/B4/continuous"]:
    rec = S4[rk]; bits = np.array(rec["bits"])
    cnt = collections.Counter(bits.tolist())
    by_type = collections.Counter(x.rsplit(".", 1)[1] for x, b in zip(lin, bits) if b == 2)
    by_type_hi = collections.Counter(x.rsplit(".", 1)[1] for x, b in zip(lin, bits) if b >= 6)
    layers2 = sorted({int(x.split(".")[2]) for x, b in zip(lin, bits) if b == 2})
    print(f"{rk:22s} counts {dict(sorted(cnt.items()))} obj {rec['objective']:.4f} tiers {rec.get('tiers','')} 2-bit by type {dict(by_type)} >=6 by type {dict(by_type_hi)}")
# note: lin is sorted alphabetically; s4 bits are in S.W.linears order (state-dict order). check same order
sd_order_note = "WARNING: lin (sorted) may differ from state-dict order used by s4 bits; by-type counts above assume sorted order"
print(sd_order_note)

print("\n== V9 Spearman checks")
p1 = json.load(open(PX + "p1_C1.json")); p3 = json.load(open(PX + "p3_none.json"))
try:
    tm = json.load(open(PX + "typemean-p1_C1.json"))
except Exception as e:
    tm = None
def types(x): return x.rsplit(".", 1)[1]
for b in (2, 3, 4):
    y = vec("bg16", b)
    xs = np.array([p1[x][f"b{b}"] for x in lin])
    print(f"b{b}: P1 all {spearmanr(xs, y).statistic:.3f}; P1/n vs dKL/n {spearmanr(xs/n, y/n).statistic:.3f}; params {spearmanr(n, y).statistic:.3f};"
          + (f" typemean {spearmanr([tm[x][f'b{b}'] for x in lin], y).statistic:.3f}" if tm else ""))
    wt = {}
    for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        idx = [i for i, x in enumerate(lin) if types(x) == t]
        wt[t] = round(spearmanr(xs[idx], y[idx]).statistic, 3)
    print("   within type P1:", wt, "median", np.median(list(wt.values())))
# layer index as a control
layer = np.array([int(x.split(".")[2]) for x in lin])
for b in (3, 4):
    y = vec("bg16", b)
    print(f"b{b}: Spearman(layer index, dKL) {spearmanr(layer, y).statistic:.3f}; per-weight {spearmanr(layer, y/n).statistic:.3f}")
# H8
for (bg, b) in sorted(S):
    print(f"H8 {bg} b{b}: C1p vs C2 {spearmanr(vec(bg,b,'C1p'), vec(bg,b,'C2')).statistic:.3f}")
# H4 like-for-like
print("bg16 (dKL3-dKL4) vs bg3 gain(4)=-cost4: %.3f" % spearmanr(vec("bg16", 3) - vec("bg16", 4), -vec("bg3", 4)).statistic)
print("bg16 (dKL2-dKL3) vs bg3 cost2: %.3f" % spearmanr(vec("bg16", 2) - vec("bg16", 3), vec("bg3", 2)).statistic)
print("bg16 dKL4 vs bg3 -cost4 (as analysis): %.3f" % spearmanr(vec("bg16", 4), -vec("bg3", 4)).statistic)
print("bg16 dKL2 vs bg3 cost2 (as analysis): %.3f" % spearmanr(vec("bg16", 2), vec("bg3", 2)).statistic)
print("bg16 dKL3 vs dKL4 (same bg): %.3f ; dKL2 vs dKL3: %.3f" % (spearmanr(vec("bg16", 3), vec("bg16", 4)).statistic, spearmanr(vec("bg16", 2), vec("bg16", 3)).statistic))

print("\n== V10 H6 concentration and per-type means (bg16)")
for b in (4, 3):
    dk = vec("bg16", b); pw = dk / n; order = np.argsort(-pw); cum = np.cumsum(n[order]) / n.sum()
    k5 = int(np.searchsorted(cum, 0.05) + 1)
    print(f"b{b}: top {k5} matrices by dKL/weight = {cum[k5-1]:.4f} of weights carry {dk[order[:k5]].sum()/dk.sum():.4f} of sum dKL;"
          f" top-10 by total dKL {np.sort(dk)[::-1][:10].sum()/dk.sum():.3f}; max/min per-weight ratio {pw.max()/pw.min():.1f}")
    bt = collections.defaultdict(list)
    for x, v in zip(lin, pw): bt[types(x)].append(v)
    print("   per-weight dKL by type (median, min, max) x1e9:", {t: (round(np.median(v)*1e9, 2), round(min(v)*1e9, 2), round(max(v)*1e9, 2)) for t, v in bt.items()})
    # share of variance of log per-weight dKL explained by type
    lg = np.log10(pw); tt = np.array([types(x) for x in lin])
    means = {t: lg[tt == t].mean() for t in set(tt)}
    resid = lg - np.array([means[t] for t in tt])
    print(f"   var(log10 dKL/w) {lg.var():.4f}, within-type residual var {resid.var():.4f} -> type explains {1-resid.var()/lg.var():.2f}")
    top = [lin[i] for i in order[:k5]]
    print("   top:", top)

print("\n== V11 H5 deciles (probe mean)")
u4p = mk("s1/uniform4@probe", PROBE)
for kind in ("row", "col", "hidden", "kvgroup"):
    dk = [mk(f"s3/{kind}/decile{i}", PROBE) for i in range(10)]
    rk = [mk(f"s3/{kind}/random10_{i}", PROBE) for i in range(3)]
    print(f"{kind}: d0 {dk[0]:.4f} /U4 {dk[0]/u4p:.3f} min-decile {min(dk):.4f} (idx {int(np.argmin(dk))}) random {np.round(rk,3)} sum deciles {sum(dk):.3f} vs uniform2@probe {mk('s1/uniform2@probe', PROBE):.3f}")

print("\n== V12 token/sequence heterogeneity (full sets)")
def tok(key):
    return np.load(D + "tokens/" + key.replace("/", "_") + ".npz")
for key in ("s1_uniform4", "s1_uniform3", "s4_B4_bg16_t6-4-3_sens", "s4_B4_units_t8-4-2_sens"):
    z = tok(key)
    for d in ("E1", "E2"):
        t = z[d].astype(np.float64); flat = np.sort(t.ravel())[::-1]
        s = t.mean(1)
        print(f"{key} {d}: mean {t.mean():.4f}; top1% tokens share {flat[:len(flat)//100].sum()/flat.sum():.3f}; top10% {flat[:len(flat)//10].sum()/flat.sum():.3f}; "
              f"seq CV {s.std()/s.mean():.2f}; max seq share {s.max()/s.sum():.3f}; median token {np.median(flat):.4f}")
# per-sequence ratio for the best arm
for arm in ("s4/B4/bg16/t6-4-3/sens", "s4/B4/units/t8-4-2/sens", "s4/B4/bg16/t8-4-3/sens"):
    for d in ("E1", "E2", "E3"):
        a, b = seq(arm, d), seq("s1/uniform4", d)
        print(f"{arm} {d}: frac sequences arm<uniform {np.mean(a<b):.3f}; median per-seq ratio {np.median(a/b):.3f}; ratio of means {a.mean()/b.mean():.3f}")

print("\n== V13 s5 and E3")
for rest in ("rest3", "rest4"):
    uni = "s1/uniform3" if rest == "rest3" else "s1/uniform4"
    for q in ("bf16", "rtn8", "m4"):
        k = f"s5/{rest}/top_{q}"
        print(f"{k}: vs bf16-top E1 {m(k,'E1')/m(f's5/{rest}/top_bf16','E1'):.4f} E2 {m(k,'E2')/m(f's5/{rest}/top_bf16','E2'):.4f}; vs uniform E1 {m(k,'E1')/m(uni,'E1'):.4f} E2 {m(k,'E2')/m(uni,'E2'):.4f} E3 {m(k,'E3')/m(uni,'E3'):.4f}")
# top-20 calib_full
cf = [k for k in E if k.endswith("/3@calib_full") and k != "s2/bg16@calib_full"]
base = m("s2/bg16@calib_full", "C1p")
full = np.array([m(k, "C1p") - base for k in cf]); probe = np.array([S[("bg16", 3)][SING.match(k.removesuffix("@calib_full")).group(2)]["C1p"] for k in cf])
print(f"top20 16 vs 128 seq: n {len(cf)} Spearman {spearmanr(probe, full).statistic:.3f} median ratio {np.median(full/probe):.3f} range {np.min(full/probe):.3f}-{np.max(full/probe):.3f}")
