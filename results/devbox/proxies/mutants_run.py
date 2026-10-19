"""Mutant runner for tests/test_proxies.py: apply each mutant to mpq/proxies.py, run its test, restore.

Usage (repo root): .venv/bin/python results/devbox/proxies/mutants_run.py [name-prefix ...] | tee results/devbox/proxies/mutants_run.log
"""
import pathlib
import subprocess
import sys

repo = pathlib.Path(__file__).resolve().parents[3]
src = repo / "mpq/proxies.py"
M = [
 ("M-P1 output hook", "self.handles = [m.register_forward_pre_hook(self._hook(n)) for n, m in mods.items()]",
  "self.handles = [m.register_forward_hook(lambda mod, a, o, f=self._hook(n): f(mod, (o,))) for n, m in mods.items()]",
  "test_hook_hessian_equals_explicit"),
 ("M-P2 identity H", "    dH = delta @ H\n", "    H = torch.eye(H.shape[0], dtype=H.dtype)\n    dH = delta @ H\n",
  "test_planted_outlier_channel"),
 ("M-P3 row axis", "    rows = prod.sum(1)\n", "    rows = prod.sum(0)\n", "test_row_scores_isolated"),
 ("M-P4 dropped delta factor", "    rows = prod.sum(1)\n", "    rows = dH.double().sum(1)\n", "test_row_sum_equals_matrix_p1"),
 ("M-P5 k mapped to o (in sharing detection)", "            leader_of[n] = lead\n",
  "            leader_of[n] = lead\n        leader_of = {n: ('self_attn.o_proj' if n == 'self_attn.k_proj' else v) for n, v in leader_of.items()}\n",
  "test_shared_input_mapping"),
 ("M-P5b k mapped to o (after the equality check)", "        lmap = {name(n): name(lead) for n, lead in leader_of.items()}\n",
  "        lmap = {name(n): name(lead) for n, lead in leader_of.items()}\n        lmap[name('self_attn.k_proj')] = name('self_attn.o_proj')\n",
  "test_shared_input_mapping"),
 ("M-P6 empirical Fisher", "            y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)[:, 0]",
  "            y = torch.cat([x[0, 1:], x[0, :1]])", "test_fisher_finite_difference"),
 ("M-P7 wrong bit width", "return torch.from_numpy(quant.rtn(w.numpy(), bits, group))",
  "return torch.from_numpy(quant.rtn(w.numpy(), bits + 1, group))", "test_delta_is_mpq_quant_error"),
]
sel = sys.argv[1:]
orig = src.read_text()
try:
    for name, a, b, test in M:
        if sel and not any(name.startswith(s) for s in sel):
            continue
        assert orig.count(a) == 1, name
        src.write_text(orig.replace(a, b))
        r = subprocess.run([str(repo / ".venv/bin/python"), "-m", "pytest", "-q", "-x", f"tests/test_proxies.py::{test}"],
                           cwd=repo, capture_output=True, text=True)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("E ")][:2]
        print(f"{name} | {test} | rc={r.returncode} | {r.stdout.strip().splitlines()[-1]} | "
              f"{' / '.join(ln[2:].strip()[:140] for ln in lines)}", flush=True)
finally:
    src.write_text(orig)
r = subprocess.run([str(repo / ".venv/bin/python"), "-m", "pytest", "-q", "tests/test_proxies.py"], cwd=repo,
                   capture_output=True, text=True)
print("restored:", r.stdout.strip().splitlines()[-1])
