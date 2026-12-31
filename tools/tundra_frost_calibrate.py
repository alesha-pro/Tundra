# SPDX-License-Identifier: MIT
"""Collect Qwen4 expert statistics for tundra_quantize_frost.py.

Use one visible GPU and a Transformers build with qwen4_moe. Input is a
JSON list of equally long token sequences, or records with prompt_ids and
continuation_ids (the final continuation token is a label). Select a clean
corpus disjoint from evaluation, for example 128 sequences of 384 tokens.
For FROST4, --margin adds an unquantized pass for the top-two logit gaps
and weights each observation by the gap sensitivity and router probability.
The FP8 ngram table is cached in host memory. Budget 165 GiB of system RAM.
"""

import argparse
import json
from pathlib import Path
import time
import types
import torch as t
import torch.nn.functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from safetensors import safe_open


def seq(r):
    return r if isinstance(r, list) else r["prompt_ids"] + r["continuation_ids"][:-1]


def get(k):
    return files[idx[k]].get_tensor(k)


def load(k):
    return get(prefix + k)


def clock(*x):
    print(time.strftime("%T"), *x, flush=True)


class Table(t.nn.Module):
    def __init__(self):
        super().__init__()
        p = "layers.1.ple.ple_embedding.ngram_embedding."
        self.scale = load(p + "weight_scale").item()
        self.weight = t.empty(0)
        self.data = t.cat(
            [load(p + f"shard_{i}.weight").view(t.uint8) for i in range(128)]
        )
        self.pre = {}

    def forward(self, x):
        a = x.cpu().contiguous()
        key = a.numpy().tobytes()
        if key not in self.pre:
            self.pre[key] = (
                self.data[a].cuda().view(t.float8_e4m3fn).float() * self.scale
            ).bfloat16()
        return self.pre[key]


def collect(l):
    p = f"layers.{l}."
    d = {
        k[len(prefix + p) :]: get(k)
        for k in idx
        if k.startswith(prefix + p)
        and ".experts." not in k
        and "ngram_embedding." not in k
    }
    for proj, n, k in [("gate", 512, 2048), ("up", 512, 2048), ("down", 2048, 512)]:
        key = p + "mlp.experts."
        for suf in ["weight", "weight_scale_inv"]:
            vs = [load(key + f"{i}.{proj}_proj.{suf}") for i in range(256)]
            d[proj + suf] = t.stack(
                [v.view(t.uint8) if suf == "weight" else v for v in vs]
            )
    return d


def dequant(cpu):
    d = {k: x.cuda() for k, x in cpu.items() if "." in k}

    def proj(s):
        x = cpu[s + "weight"].cuda().view(t.float8_e4m3fn)
        scale = cpu[s + "weight_scale_inv"].cuda()
        n, k = x.shape[1:]
        y = x.view(-1, n // 128, 128, k // 128, 128).float()
        return y.mul_(scale[:, :, None, :, None]).view_as(x).bfloat16()

    d["mlp.experts.gate_up_proj"] = t.cat([proj("gate"), proj("up")], 1)
    d["mlp.experts.down_proj"] = proj("down")
    return d


def layer(l, d):
    with t.device("meta"):
        m = hf.Qwen4MoeTextDecoderLayer(cfg, l)
    if l == 1:
        m.ple.ple_embedding.ngram_embedding = table
    m.load_state_dict(d, assign=True, strict=True)
    return m.eval()


def a8(x):
    u = x.float().reshape(-1, 32)
    a = u.abs().amax(1, True) / 127
    return (
        ((u / a.clamp_min(1.0e-30)).round().clamp_(-127, 127) * a.half().float())
        .view_as(x)
        .bfloat16()
    )


def routed(self, x, ids, r):
    # Keep expert-major accumulation order, skip dense one-hot mask.
    y = t.zeros_like(x)
    order = ids.T.contiguous().flatten().argsort(stable=True)
    ns = t.bincount(ids.flatten(), minlength=256).tolist()
    ix = order % x.size(0)
    wt = r.T.contiguous().flatten()[order, None]
    gx = x[ix]
    hh = []
    start = 0
    for i, n in enumerate(ns):
        if not n:
            continue
        s = slice(start, start + n)
        start += n
        g, u = F.linear(gx[s], self.gate_up_proj[i]).chunk(2, -1)
        h = F.silu(g) * u
        if self.buf is not None:
            hh.append(h)
        v = F.linear(h, self.down_proj[i])
        y.index_add_(0, ix[s], v * wt[s])
    if self.buf is not None:
        self.buf.append((gx, t.cat(hh), ids.T.contiguous().flatten()[order], wt, ix))
    return y


def prepare(batch):
    ids = t.tensor([seq(r) for r in batch], device="cuda")
    x = F.embedding(ids.cpu(), emb).cuda()
    pos = t.arange(x.shape[1], device="cuda").view(1, 1, -1).expand(3, len(batch), -1)
    mask = hf.create_compression_mask(
        config=cfg, inputs_embeds=x, attention_mask=None, cache=None
    )
    return x.repeat(1, 1, 4), dict(
        position_embeddings=rot(x, pos), attention_mask=mask, ple_input_ids=ids
    )


def moments(x, rho, ids):
    dim = x.size(1)
    u = t.zeros((6, 256, dim), dtype=t.float32, device="cuda")
    for a, p, q in zip(x.split(32768), rho.split(32768), ids.split(32768)):
        v = a.float()
        for j, f in enumerate([v, v.abs(), v.square()]):
            u[j].index_add_(0, q, f)
            u[j + 3].index_add_(0, q, p * f)
    return u


def gram(x, rho, scale, n, a8):
    # Expert order is stable, no padding across expert boundaries.
    H = []
    C = []
    for v, p, s in zip(x.split(n), rho.split(n), scale):
        raw = v.float() / s
        a = a8(raw).float()
        D = a.size(1)
        u = (a * p).view(-1, D // 8, 8).transpose(0, 1).transpose(1, 2)
        H.append(u @ a.view(-1, D // 8, 8).transpose(0, 1))
        C.append(u @ (raw - a).view(-1, D // 8, 8).transpose(0, 1))
    return t.stack(H), t.stack(C)


def summarize(x, ids, p, n, down, margin):
    u = moments(x, p, ids)
    a = t.tensor(n, device="cuda").float()[:, None]
    sm = t.zeros((256, 2), device="cuda").index_add_(0, ids, t.cat([p, p * p], 1))
    eff = sm[:, :1] ** 2 / sm[:, 1:].clamp_min(1.0e-20)
    x0 = (u[:3] + 256 * (u[:3].sum(1, True) / len(x))) / (a + 256)
    eb = eff / (eff + 64)
    v = u[3:] / sm[:, :1].clamp_min(1e-18)
    pooled = u[3:].sum(1, True) / p.sum()
    weighted = eb * v + (1 - eb) * pooled
    # Two-level shrinkage, including n0=256 for a rare expert.
    w = (weighted * a + 256 * pooled) / (a + 256)
    if down:
        scale = (
            (w[1] / w[1].mean(1, True).clamp_min(1e-8))
            .clamp_min(0.01)
            .pow(0.45)
            .clamp_(0.25, 4)
        )
    else:
        scale = t.ones_like(w[0])
    if margin:
        return dict(weighted=w.cpu(), eff=eff.cpu(), scale=scale.cpu())
    H, C = gram(x, p, scale, n, a8)
    beta = (a / (a + 256) * eb)[:, :, None, None]
    H = H / sm[:, :1, None, None].clamp_min(1e-18) * beta
    C = C / sm[:, :1, None, None].clamp_min(1e-18) * beta
    prior = (pooled[2] / scale.square()).view(256, -1, 8)
    H.diagonal(dim1=-2, dim2=-1).add_(
        (1 - beta.squeeze(-1)) * prior + 0.02 * prior.mean(2, True) + 1e-10
    )
    # H^-1=R^T R, C=Xq^T(X-Xq). Store W* shift operator and normalized upper rows.
    H = 0.5 * (H + H.transpose(-2, -1))
    ri = t.linalg.inv_ex(H).inverse
    R = t.linalg.cholesky(ri)
    U = R.transpose(-1, -2).contiguous()
    U /= U.diagonal(dim1=-2, dim2=-1).clone()[..., None]
    corr = (ri @ C).transpose(-2, -1).contiguous()
    assert t.isfinite(U).all() and t.isfinite(corr).all()
    return dict(
        plain=x0.cpu(),
        weighted=w.cpu(),
        eff=eff.cpu(),
        scale=scale.cpu(),
        U=U.cpu(),
        corr=corr.cpu(),
        H=H.cpu(),
    )


def sensitivities(ctx):
    """Replay the unquantized network on the same tokens and in the same order."""
    states = list(ctx)
    for l in range(40):
        net = layer(l, dequant(collect(l)))
        net.mlp.experts.buf = None
        net.mlp.experts.forward = types.MethodType(routed, net.mlp.experts)
        for j, (x, kw) in enumerate(states):
            states[j] = (net(x, **kw), kw)
        del net.mlp.experts.forward, net
        clock("margin", l)
    mixer = hf.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict(
        {k: load("hyper_connection_mixer." + k).cuda() for k in mixer.state_dict()},
        assign=True,
    )
    head = get("lm_head.weight").cuda()
    weights = []
    for x, _ in states:
        hidden = mixer(x).reshape(-1, head.shape[1])
        scores = t.cat([F.linear(a, head).topk(2, 1).values.float() for a in hidden.split(64)])
        gap = scores[:, 0] - scores[:, 1]
        weights.append(1 + 3 * t.exp2(-2 * (gap - 1).abs()))
    return weights


@t.inference_mode()
def main():
    global table, rot, emb, idx, files, prefix, cfg
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fp8", "corpus", "stats"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--margin", action="store_true", help="Collect margin-weighted FROST4 statistics"
    )
    args = parser.parse_args()
    inp = json.loads(args.corpus.read_text())
    if (
        not inp
        or len({len(seq(r)) for r in inp}) != 1
        or not 1 <= len(seq(inp[0])) <= 384
    ):
        parser.error("Use nonempty sequences of equal length up to 384 tokens")
    if t.cuda.device_count() != 1:
        parser.error("Select one visible device")
    cfg = hf.Qwen4MoeTextConfig(
        **json.loads((args.fp8 / "config.json").read_text())["text_config"]
    )
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    prefix = "model.language_model."
    idx = json.loads((args.fp8 / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    files = {
        f: safe_open(args.fp8 / f, framework="pt", device="cpu")
        for f in set(idx.values())
    }
    args.stats.mkdir(parents=True, exist_ok=False)
    t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    t.backends.cuda.matmul.allow_tf32 = False
    emb = load("embed_tokens.weight")
    rot = hf.Qwen4MoeTextRotaryEmbedding(config=cfg).cuda()
    table = Table()
    ctx = [prepare(inp[i : i + 16]) for i in range(0, len(inp), 16)]
    importance = sensitivities(ctx) if args.margin else None
    out = []
    for l in range(40):
        d = dequant(collect(l))
        net = layer(l, d)
        e = net.mlp.experts
        e.forward = types.MethodType(routed, e)
        e.buf = []
        for j, (x, kw) in enumerate(ctx):
            ctx[j] = (net(x, **kw), kw)
        del e.forward
        ids = t.cat([a[2] for a in e.buf])
        order = ids.argsort(stable=True)
        ids = ids[order].long()
        n = t.bincount(ids, minlength=256).tolist()
        prob = t.cat([a[3] for a in e.buf])[order].float()
        if importance is not None:
            # Gather in routed token order before the global expert sort.
            sharp = t.cat([importance[j][a[4]] for j, a in enumerate(e.buf)])[order, None]
            p = t.exp2(1.5 * t.log2(prob.clamp_min(1e-8)) + t.log2(sharp))
        else:
            p = prob.square()
        rec = {"method": "margin" if args.margin else "gptaq"}
        for i, name in enumerate(["down", "gu"]):
            # Concatenate and reorder one matrix at a time.
            big = t.cat([a[1 - i] for a in e.buf])[order]
            rec[name] = summarize(big, ids, p, n, i == 0, args.margin)
            del big
        del e.buf, e, net, d
        rec["n"] = n
        t.save(rec, args.stats / f"stat{l}.pt")
        a = rec["down"]["scale"]
        out.append(
            dict(
                layer=l,
                counts=n,
                n_eff=rec["gu"]["eff"].flatten().tolist(),
                alpha=[float(a.min()), float(a.mean()), float(a.max())],
                coverage=sum(j > 0 for j in n),
                prior256=sum(j < 256 for j in n),
                peak=t.cuda.max_memory_allocated(),
            )
        )
        (args.stats / "coverage.json").write_text(json.dumps(out))
        clock(
            "stats",
            l,
            min(n),
            max(n),
            out[-1]["coverage"],
            round(out[-1]["peak"] / 2**30, 3),
        )


if __name__ == "__main__":
    main()
