import struct, json, os, sys
import ml_dtypes
import numpy as np
from safetensors import safe_open

GROUP = 128

def quantize(w, group=GROUP):
    w = np.asarray(w, np.float32).ravel()
    n = w.size
    ng = (n + group - 1) // group
    wp = np.pad(w, (0, ng * group - n), mode="edge")
    g = wp.reshape(ng, group)
    mn, mx = g.min(1), g.max(1)
    rng = mx - mn
    scale = np.where(rng > 0, rng / 15.0, 1.0).astype(np.float32)
    zero = (-mn / scale).astype(np.float32)
    q = np.clip(np.rint(g / scale[:, None] + zero[:, None]), 0, 15).astype(np.uint8).ravel()[:n]
    return n, scale, zero, q

def pack(q):
    if q.size % 2:
        q = np.concatenate([q, np.zeros(1, np.uint8)])
    return (q[0::2] | (q[1::2] << 4)).astype(np.uint8)

def dequant(n, group, scale, zero, packed):
    q = np.empty(packed.size * 2, np.uint8)
    q[0::2], q[1::2] = packed & 15, packed >> 4
    gi = np.arange(n, dtype=np.int64) // group
    return (q[:n].astype(np.float32) - zero[gi]) * scale[gi]

def write_int4(path, n, scale, zero, packed, group=GROUP):
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x494E5434, n, group))
        f.write(scale.tobytes()); f.write(zero.tobytes()); f.write(packed.tobytes())

def main(src, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    with safe_open(src, framework="np") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            if t.ndim != 2:
                continue
            w = t.astype(np.float32)
            n, sc, ze, q = quantize(w)
            pk = pack(q)
            fname = name.replace(".", "_") + ".int4"
            write_int4(os.path.join(out_dir, fname), n, sc, ze, pk)
            dq = dequant(n, GROUP, sc, ze, pk)
            err = np.abs(dq - w.ravel())
            assert not np.isnan(dq).any()
            assert err.max() < (sc.max() * 0.75 + 1e-6), f"{name}: quant error too high"
            manifest[name] = {"file": fname, "shape": list(t.shape), "numel": n,
                              "max_err": float(err.max()), "mean_err": float(err.mean())}
            print(f"{name}: numel={n} max_err={err.max():.3e} mean_err={err.mean():.3e}")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: quantize_int4.py <input.safetensors> <output_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])

