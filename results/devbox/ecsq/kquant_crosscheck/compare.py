import sys, subprocess, json, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts"); sys.path.insert(0, "../gguf-compression"); sys.path.insert(0, "tests")
from mpq import ecsq
import kquants, gguf.quants as gq
from ecsq_study import load_bf16, model_file
from test_ecsq import pack_q3k
S = sys.argv[1]; path = model_file(); out = {}
for nm in ["model.layers.0.self_attn.q_proj", "model.layers.13.mlp.down_proj", "model.layers.27.self_attn.v_proj"]:
    W = np.ascontiguousarray(load_bf16(path, nm + ".weight")).reshape(-1)
    W.astype(np.float32).tofile(f"{S}/w.f32")
    for kind in ["Q3_K", "Q4_K", "Q5_K", "Q6_K"]:
        subprocess.run([f"{S}/kqref", kind, f"{S}/w.f32", f"{S}/ref.bin"], check=True)
        ref = np.fromfile(f"{S}/ref.bin", np.uint8)
        rec, f = ecsq.KQUANT[kind](W)
        mine = (pack_q3k(f) if kind == "Q3_K" else np.asarray(kquants.PACK[kind](f), np.uint8)).reshape(-1)
        bs = ecsq.KQ_BYTES[kind]
        blk_eq = (ref.reshape(-1, bs) == mine.reshape(-1, bs)).all(1).mean()
        rref = gq.dequantize(ref, getattr(gq.GGMLQuantizationType, kind)).reshape(-1)
        r = {"blocks_identical": float(blk_eq), "mse_ours": ecsq.mse(W, rec), "mse_llamacpp": ecsq.mse(W, rref)}
        r["mse_rel_diff"] = r["mse_ours"] / r["mse_llamacpp"] - 1
        out[f"{nm}|{kind}"] = r; print(nm, kind, r, flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
