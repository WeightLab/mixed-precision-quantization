"""QAT plan step 3 (research/QAT_PLAN.md): block-wise tuning of llama.cpp's k-quant tensors (``--tune-types``: Q4_K,
Q5_K, Q6_K, Q8_0) against the BF16 model, in
the format (Block-AP style, EfficientQAT Sec. 3.2). For each decoder block in order: the student block (its seven
linears as fake-quantizers of their own type (Q4KFake and the others in ``mpq/kquant.py``), initialised from llama.cpp's file and the BF16 weights; norms frozen) takes the outputs of the
already tuned student blocks; the target is the BF16 block's output on the BF16 model's own input; loss the mean
squared error of the block output; Adam over the latent weights, and over d/dmin and the 6-bit scales and minimums when
``--lr-d-rel`` and ``--lr-s`` are not 0 (every run from session AQ on sets both to 0: codes only).

Calibration: the first ``--train-seqs`` sequences of ``--calib`` (C1 by default; llama.cpp's imatrix used all 128 of
the same set); block MSE reported on the last ``--val-seqs`` (not trained on). The tied embedding stays BF16 for the student's input here (the harness then
evaluates the tuned tensors with its usual embedding). Writes per linear the dequantized tensor
``<save-dir>/<name>.npy`` (for the harness, as a tier directory) and the packed blocks ``<name>.kblocks.npy`` (in the
tensor's own type; ``<name>.q4k.npy`` before Q5_K, Q6_K and Q8_0 were added); per block a record in
``<out>/blocks.jsonl``.

    python scripts/qat_blockwise.py --gguf work/llamacpp_f/Q4_K_S-imat-pure.gguf --save-dir work/qat/q4k \
        --out results/desktop/qat/run1 --blocks 0-27 --epochs 2 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prep_baselines import KNOWN_REVISIONS, LINEAR_SUFFIXES

from mpq import data
from mpq import kquant as kq


def permute_rows(w: torch.Tensor, n_head: int) -> torch.Tensor:
    """HF row order -> GGUF row order of attn_q / attn_k in a permuted architecture (``LlamaModel.permute``)."""
    r = w.shape[0]
    return (
        w.reshape(n_head, 2, r // n_head // 2, *w.shape[1:])
        .transpose(1, 2)
        .reshape(w.shape)
    )


def unpermute_rows(w: torch.Tensor, n_head: int) -> torch.Tensor:
    """Inverse of permute_rows (mpq.baselines.llamacpp._unpermute)."""
    r = w.shape[0]
    return (
        w.reshape(n_head, r // n_head // 2, 2, *w.shape[1:])
        .transpose(1, 2)
        .reshape(w.shape)
    )


class FakeLinear(torch.nn.Module):
    """A linear whose weight is a fake-quantized GGUF tensor. The fake holds the tensor in GGUF row order; ``heads``
    set (attn_q / attn_k of a permuted architecture) puts the rows back in HF order. The HF bias, if any, is kept."""

    def __init__(
        self,
        fake: kq.Q4KFake,
        bias: torch.Tensor | None = None,
        heads: int | None = None,
        checkpoint: bool = False,
    ):
        super().__init__()
        self.fake = fake
        self.bias = bias
        self.heads = heads
        self.checkpoint = checkpoint

    def hf_weight(self) -> torch.Tensor:
        if self.checkpoint and torch.is_grad_enabled():
            # recompute the quantizer in the backward pass instead of keeping its intermediates (several tensors of
            # the weight's size per linear): same values and gradients, less memory
            from torch.utils.checkpoint import checkpoint

            w = checkpoint(self.fake, use_reentrant=False)
        else:
            w = self.fake()
        return unpermute_rows(w, self.heads) if self.heads else w

    def forward(self, x):
        return torch.nn.functional.linear(x, self.hf_weight(), self.bias)


CKPT_AUTO_WEIGHTS = 80e6


def parse_blocks(s: str, n: int) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    if out != list(range(out[-1] + 1)) or out[-1] >= n:
        raise ValueError(
            f"blocks {s!r}: must be 0..k with k < {n} (each block takes the tuned blocks before it)"
        )
    return out


def param_groups(fakes: dict, lr_w: float, lr_d_rel: float, lr_s: float) -> list[dict]:
    """Adam groups: latent weights at lr_w; each float scale (d, dmin) at lr_d_rel times its mean magnitude (they are
    about 1e-4 to 1e-3, so a fixed rate would be either inert or too large); the integer-valued scales (Q4_K/Q5_K
    6-bit scales and minimums, Q6_K int8 scales; integer units) at lr_s."""
    groups = []
    for f in fakes.values():
        groups.append({"params": [f.w], "lr": lr_w})
        for p in f.scale_params():
            groups.append(
                {
                    "params": [p],
                    "lr": lr_d_rel * float(p.detach().abs().mean().clamp_min(1e-8)),
                }
            )
        if f.int_params():
            groups.append({"params": f.int_params(), "lr": lr_s})
    return groups


def snapshot(fakes: dict) -> dict:
    return {k: [p.detach().clone() for p in f.parameters()] for k, f in fakes.items()}


@torch.no_grad()
def restore(fakes: dict, snap: dict) -> None:
    for k, f in fakes.items():
        for p, v in zip(f.parameters(), snap[k], strict=True):
            p.copy_(v)


def linear_order(model) -> list[str]:
    """Linears in state_dict order (the order of session L's tier lists)."""
    return [
        n.removesuffix(".weight")
        for n in model.state_dict()
        if n.endswith(".weight") and n.split(".")[-2] in LINEAR_SUFFIXES
    ]


def sources(lin: list[str], a) -> dict[str, tuple[str | None, str | None]]:
    """linear -> (GGUF file holding its tier's blocks, or None for BF16; the tier's dequantized .npy). Without --plan
    every linear comes from --gguf."""
    if not a.plan:
        return {m: (a.gguf, None) for m in lin}
    import session_g as sg

    tiers = json.loads(Path(a.plan).read_text())["arms"][a.arm]["tiers"]
    if len(tiers) != len(lin):
        raise SystemExit(f"{a.arm}: {len(tiers)} tiers for {len(lin)} linears")
    out = {}
    for m, t in zip(lin, tiers, strict=True):
        if t == sg.EXACT:
            out[m] = (None, None)
        else:
            d = sg.TIERS[t][0]
            out[m] = (
                str(Path(a.llama_dir) / f"{d}.gguf"),
                str(Path(a.llama_dir) / d / f"{m}.npy"),
            )
    return out


def forward(layer, x, pos) -> torch.Tensor:
    o = layer(x, position_embeddings=pos)
    return o[0] if isinstance(o, tuple) else o


def block_mse(layer, X, Y, pos, batch, dev) -> float:
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, X.shape[0], batch):
            y = Y[s : s + batch].to(dev)
            tot += float(
                (forward(layer, X[s : s + batch].to(dev), pos) - y).pow(2).sum()
            )
            n += y.numel()
    return tot / n


def last_epoch_mean(losses: list, n_tr: int, batch: int) -> float | None:
    """Mean training loss over the last epoch's steps: ceil(n_tr / batch) of them (a partial last batch is a step;
    until 2026-11-14 n_tr // batch left it out when n_tr was not a multiple of batch)."""
    if not losses:
        return None
    return float(np.mean(losses[-max(1, -(-n_tr // batch)) :]))


def run_layer(layer, X, pos, batch, dev) -> torch.Tensor:
    out = torch.empty_like(X)
    with torch.no_grad():
        for s in range(0, X.shape[0], batch):
            out[s : s + batch] = forward(layer, X[s : s + batch].to(dev), pos).cpu()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="0-27")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--train-seqs", type=int, default=112)
    ap.add_argument("--val-seqs", type=int, default=16)
    ap.add_argument("--lr-w", type=float, default=1e-5)
    ap.add_argument("--lr-d-rel", type=float, default=1e-3)
    ap.add_argument("--lr-s", type=float, default=1e-2)
    ap.add_argument(
        "--grad-clip",
        type=float,
        default=0.0,
        help="max gradient norm per step (0: none)",
    )
    ap.add_argument(
        "--keep-best",
        action="store_true",
        help="after each epoch, keep the parameters with the lowest held-out block MSE, the initial ones included",
    )
    ap.add_argument(
        "--plan",
        help="session L plan (l_plan.json): tune the linears of --arm at their own tiers",
    )
    ap.add_argument("--arm", help="arm key in --plan")
    ap.add_argument(
        "--llama-dir",
        default="work/llamacpp_f",
        help="session G's tier files (with --plan)",
    )
    ap.add_argument(
        "--tune-types",
        nargs="+",
        default=["Q4_K", "Q5_K"],
        help="GGUF types tuned; others frozen",
    )
    ap.add_argument(
        "--student-emb",
        help=".npy embedding for the student's input (default: the BF16 embedding)",
    )
    ap.add_argument(
        "--calib",
        default="C1",
        help="calibration set (C1: English; C3: English, Catalan, code)",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--checkpoint",
        choices=("auto", "on", "off"),
        default="auto",
        help="recompute each fake-quantized weight in the backward pass; auto: on when a block's tuned linears hold "
        f"more than {CKPT_AUTO_WEIGHTS / 1e6:.0f} M weights (a GTX 1050 Ti peaked at 2.81 GB with 67 M without it)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="torch seed (the order of the training sequences)",
    )
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--data-tag", default="qwen3-0.6b-base")
    a = ap.parse_args()
    import copy

    import gguf
    from transformers import AutoModelForCausalLM

    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(a.device)
    out, save = Path(a.out), Path(a.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    save.mkdir(parents=True, exist_ok=True)
    # the checkpoint's own dtype (bf16 for the models used): each block is cast to fp32 when it runs, which is exact,
    # so the results equal those of a model loaded in fp32 at half the memory
    model = AutoModelForCausalLM.from_pretrained(
        a.model, revision=KNOWN_REVISIONS.get(a.model), dtype="auto"
    ).eval()
    layers = model.model.layers
    blocks_todo = parse_blocks(a.blocks, len(layers))
    from mpq.baselines.llamacpp import gguf_arch

    arch = gguf_arch(a.gguf)
    tmap = gguf.get_tensor_name_map(arch["enum"], len(layers))
    heads = (
        {"q_proj": arch["n_head"], "k_proj": arch["n_head_kv"]}
        if arch["permuted"]
        else {}
    )
    lin = linear_order(model)
    src = sources(lin, a)
    readers: dict[str, dict] = {}
    ids = data.load_set(a.calib, a.data_tag)
    if a.train_seqs + a.val_seqs > ids.shape[0]:
        raise SystemExit(f"train + val sequences exceed {a.calib}'s {ids.shape[0]}")
    va = slice(
        ids.shape[0] - a.val_seqs, ids.shape[0]
    )  # training uses sequences 0..train_seqs-1
    with torch.no_grad():
        X_t = model.model.embed_tokens(torch.from_numpy(ids.astype(np.int64))).float()
        if a.student_emb:
            E = torch.from_numpy(np.load(a.student_emb).astype(np.float32))
            X_s = torch.nn.functional.embedding(
                torch.from_numpy(ids.astype(np.int64)), E
            )
        else:
            X_s = X_t.clone()
    T = ids.shape[1]
    pos_ids = torch.arange(T)[None]
    rot = type(model.model.rotary_emb)(config=model.config).to(dev)  # built in fp32
    with torch.no_grad():
        pos = rot(X_t[:1].to(dev), pos_ids.to(dev))
    conds = {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": " ".join(sys.argv),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "args": vars(a),
    }
    (out / "conditions.json").write_text(json.dumps(conds, indent=1) + "\n")
    for i in range(len(layers)):
        t0 = time.time()
        dtype0 = next(layers[i].parameters()).dtype
        teacher = layers[i].to(dev, torch.float32)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        Y = run_layer(teacher, X_t, pos, a.batch, dev)
        student = copy.deepcopy(teacher)
        teacher.to("cpu")
        for p in student.parameters():
            p.requires_grad_(False)
        fakes, lins, frozen = {}, {}, 0
        n_lin = sum(
            m.weight.numel()
            for n, m in student.named_modules()
            if n.split(".")[-1] in LINEAR_SUFFIXES
        )
        ckpt = a.checkpoint == "on" or (
            a.checkpoint == "auto" and n_lin > CKPT_AUTO_WEIGHTS
        )
        for name, mod in list(student.named_modules()):
            if name.split(".")[-1] in LINEAR_SUFFIXES:
                hf = f"model.layers.{i}.{name}"
                gfile, npy = src[hf]
                if gfile is None:  # exact (BF16): the original weight, frozen
                    np.save(
                        save / f"{hf}.npy",
                        mod.weight.detach().cpu().numpy().astype(np.float32),
                    )
                    frozen += 1
                    continue
                if gfile not in readers:
                    readers[gfile] = {t.name: t for t in gguf.GGUFReader(gfile).tensors}
                t = readers[gfile][
                    tmap.get_name(hf + ".weight", try_suffixes=(".weight",))
                ]
                ty = t.tensor_type.name
                if ty not in a.tune_types:
                    if a.plan is None:
                        raise SystemExit(f"{hf}: {ty}, not in --tune-types")
                    w = np.load(npy).astype(
                        np.float32
                    )  # the tier tensor the harness evaluates
                    with torch.no_grad():
                        mod.weight.copy_(torch.from_numpy(w))
                    np.save(save / f"{hf}.npy", w)
                    frozen += 1
                    continue
                cls = kq.FAKE[ty]
                nh = heads.get(name.split(".")[-1])
                w = mod.weight.detach().cpu()
                f = cls(
                    permute_rows(w, nh) if nh else w,
                    np.asarray(t.data, np.uint8).reshape(-1, cls.BYTES),
                ).to(dev)
                fakes[hf] = f
                lins[hf] = FakeLinear(f, mod.bias, nh, ckpt)
                parent = student.get_submodule(name.rsplit(".", 1)[0])
                setattr(parent, name.rsplit(".", 1)[1], lins[hf])
        init_q = {k: f.export()["q"] for k, f in fakes.items()}
        val_before = block_mse(student, X_s[va], Y[va], pos, a.batch, dev)
        opt = (
            torch.optim.Adam(param_groups(fakes, a.lr_w, a.lr_d_rel, a.lr_s))
            if fakes
            else None
        )
        losses = []
        n_tr = a.train_seqs
        params = [p for f in fakes.values() for p in f.parameters()]
        best = (val_before, snapshot(fakes), 0)
        val_epochs = []
        for ep in range(a.epochs if fakes else 0):
            perm = torch.randperm(n_tr)
            for s in range(0, n_tr, a.batch):
                idx = perm[s : s + a.batch]
                x, y = X_s[idx].to(dev), Y[idx].to(dev)
                loss = (forward(student, x, pos) - y).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if a.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
                opt.step()
                losses.append(float(loss))
            if a.keep_best:
                v = block_mse(student, X_s[va], Y[va], pos, a.batch, dev)
                val_epochs.append(v)
                if v < best[0]:
                    best = (v, snapshot(fakes), ep + 1)
        if a.keep_best:
            restore(fakes, best[1])
        val_after = block_mse(student, X_s[va], Y[va], pos, a.batch, dev)
        changed = 0
        total = 0
        for hf, f in fakes.items():
            e = f.export()
            changed += int((e["q"] != init_q[hf]).sum())
            total += e["q"].size
            np.save(save / f"{hf}.kblocks.npy", f.PACK(**e))
            with torch.no_grad():  # no graph (under --checkpoint it went through checkpoint(); 2026-11-14)
                w_hf = lins[hf].hf_weight()
            np.save(save / f"{hf}.npy", w_hf.cpu().numpy().astype(np.float32))
        X_s = run_layer(student, X_s, pos, a.batch, dev)
        # the teacher's output on X_t is Y, computed above from the same input and weights: the next block's input
        # (until 2026-11-14 the teacher ran again here; an estimated 8-12 % of a block's time)
        X_t = Y
        teacher.to(
            "cpu", dtype0
        )  # back to the checkpoint dtype: exact, its values came from it
        n_tuned = len(fakes)
        peak = torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else 0
        del student, fakes, lins, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        rec = {
            "block": i,
            "seconds": round(time.time() - t0, 1),
            "val_mse_before": val_before,
            "val_mse_after": val_after,
            "val_mse_epochs": val_epochs,
            "kept_epoch": best[2] if a.keep_best else a.epochs,
            "train_loss_first": losses[0] if losses else None,
            "train_loss_last_epoch_mean": last_epoch_mean(losses, n_tr, a.batch),
            "codes_changed": changed,
            "codes_total": total,
            "tuned": n_tuned,
            "frozen": frozen,
            "cuda_peak_bytes": peak,
            "checkpoint": ckpt,
        }
        with open(out / "blocks.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if i == blocks_todo[-1]:
            break
    print("QAT DONE", flush=True)


if __name__ == "__main__":
    main()
