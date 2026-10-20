"""Mutant runs for tests/test_lowmem.py and tests/test_adapter.py (NORMS 5.1): patch the module, run the named test,
restore. Run from the repo root: .venv/bin/python results/devbox/adapter/mutants_run.py | tee results/devbox/adapter/mutants_run.log"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MUTANTS = [
    (
        "L1",
        "mpq/lowmem.py",
        "            lp -= torch.logsumexp(lp, dim=-1, keepdim=True)\n            yield p0, p1, lp",
        "            yield p0, p1, lp",
        "tests/test_lowmem.py::test_chunked_log_probs_match_full",
    ),
    (
        "L2",
        "mpq/lowmem.py",
        "                lp[:, r0:r1] = lg",
        "                lp[:, 0 : r1 - r0] = lg",
        "tests/test_lowmem.py::test_chunked_log_probs_match_full",
    ),
    (
        "L3",
        "mpq/lowmem.py",
        "kl[p0:p1] = (lp.exp() * (lp - lq)).sum(-1).double().numpy()",
        "kl[p0:p1] = (lq.exp() * (lq - lp)).sum(-1).double().numpy()",
        "tests/test_lowmem.py::test_store_evaluation_matches_mpq_eval",
    ),
    (
        "L4",
        "mpq/lowmem.py",
        '        if meta["seq_sha256"][i] != ids_sha256(ids[i]):\n            raise',
        "        if False:\n            raise",
        "tests/test_lowmem.py::test_store_rejects_other_ids",
    ),
    (
        "L5",
        "mpq/lowmem.py",
        "q = quant.quantize(w_bf16[r0:r1].float().numpy(), 8, group)",
        "q = quant.quantize(w_bf16[r0:r1].float().numpy(), 4, group)",
        "tests/test_lowmem.py::test_embedding8_matches_rtn8",
    ),
    (
        "A1",
        "mpq/adapter.py",
        "        Bt = linalg.solve_triangular(L.T, Bt, lower=False)",
        "        pass",
        "tests/test_adapter.py::test_weighted_fit_is_optimal",
    ),
    (
        "A2",
        "mpq/adapter.py",
        "        Bt = linalg.solve_triangular(L.T, Bt, lower=False)",
        "        Bt = linalg.solve_triangular(L, Bt, lower=True)",
        "tests/test_adapter.py::test_weighted_fit_is_optimal",
    ),
    (
        "A3",
        "mpq/adapter.py",
        "    L = linalg.cholesky(H + damp * np.eye(H.shape[0]), lower=True)",
        "    L = linalg.cholesky(H + 1e-12 * np.eye(H.shape[0]), lower=True)",
        "tests/test_adapter.py::test_weighted_fit_is_optimal",
    ),
    (
        "A4",
        "mpq/adapter.py",
        "        s2 = self.singular**2",
        "        s2 = self.singular",
        "tests/test_adapter.py::test_captured_fraction_matches_residual",
    ),
    (
        "A5",
        "mpq/adapter.py",
        "    return 16 * r * (out_f + in_f)",
        "    return 8 * r * (out_f + in_f)",
        "tests/test_adapter.py::test_adapter_bits",
    ),
]


def main():
    for tag, rel, old, new, test in MUTANTS:
        p = ROOT / rel
        src = p.read_text()
        if src.count(old) != 1:
            print(f"{tag}: pattern not found exactly once in {rel}")
            continue
        p.write_text(src.replace(old, new))
        try:
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    test,
                    "-q",
                    "-x",
                    "--no-header",
                    "-p",
                    "no:cacheprovider",
                ],
                check=False,
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
        finally:
            p.write_text(src)
        lines = [
            ln
            for ln in r.stdout.splitlines()
            if ln.startswith(("FAILED", "PASSED", "assert", "E "))
            or "passed" in ln
            or "failed" in ln
        ]
        print(f"{tag} ({rel}: {old.strip()[:60]!r} -> {new.strip()[:40]!r}) {test}")
        for ln in lines[-4:]:
            print("    " + ln)
    # all tests green with the modules restored
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_lowmem.py",
            "tests/test_adapter.py",
            "-q",
            "--no-header",
            "-p",
            "no:cacheprovider",
        ],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print("restored:", r.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    main()
