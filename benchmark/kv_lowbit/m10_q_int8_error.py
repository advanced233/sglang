"""M10 pre-check: accuracy cost of quantizing Q to int8 on top of a low-bit KV cache.

The proposed INT4 / INT8 decode kernels would compute QK^T on int8 Tensor Cores,
so Q is quantized to int8 with one symmetric scale per (token, head); on the
INT4 path that happens after the RHT, in the rotated basis the cache lives in.
This script measures what that adds on top of the KV quantization error.

It wraps the model's SDPA attention so that every layer sees quantize-dequantize
Q / K / V (kvq_ref's INT8 / INT4+RHT per-token-head recipes) and scores real text
windows in one forward pass, so every token reads a fully quantized cache, as in
decode and in the chunk_q semantics of M1. All schemes, the BF16 reference
included, go through the same wrapper. Metrics follow M1 (m1_offline_error.py):
KL(ref || scheme) of the next-token distribution on the last --cont-len
positions, top-1 agreement, and the NLL change.

Schemes:
  bf16              reference (no quantization)
  q8                Q int8 only, BF16 KV
  int8kv            INT8 per-token-head K/V
  int8kv_q8         int8kv + Q int8
  int4kv            INT4 per-token-head K/V with RHT
  int4kv_q8         int4kv + Q int8 in the rotated basis (the kernel's choice)
  int4kv_q8_norot   int4kv + Q int8 in the original basis (does the RHT help Q?)

Example:
  python benchmark/kv_lowbit/m10_q_int8_error.py --model "$QWEN3_8B" \\
      --label qwen3-8b --out "$OUT/qerr"
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvq_ref  # noqa: E402
import m1_offline_error as m1  # noqa: E402

SCHEMES = (
    "bf16",
    "q8",
    "int8kv",
    "int8kv_q8",
    "int4kv",
    "int4kv_q8",
    "int4kv_q8_norot",
)


def _q8(x):
    return kvq_ref.int8_per_token_head(x)


def _q8_rotated(x):
    # The kernel quantizes rotated Q; int8 rounding is invariant to the
    # 1/sqrt(b) normalization, so the unnormalized rotation is equivalent.
    return kvq_ref.rht(_q8(kvq_ref.rht(x)), inverse=True).to(x.dtype)


def _fake_quant(scheme, query, key, value):
    if scheme in ("int8kv", "int8kv_q8"):
        key, value = (
            kvq_ref.int8_per_token_head(key),
            kvq_ref.int8_per_token_head(value),
        )
    elif scheme.startswith("int4kv"):
        key = kvq_ref.int4_per_token_head(key, use_rht=True)
        value = kvq_ref.int4_per_token_head(value, use_rht=True)
    if scheme in ("q8", "int8kv_q8", "int4kv_q8_norot"):
        query = _q8(query)
    elif scheme == "int4kv_q8":
        query = _q8_rotated(query)
    return query.contiguous(), key.contiguous(), value.contiguous()


def _install_wrapper():
    """Route the "sdpa" attention through _fake_quant; returns the mutable state."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    state = {"scheme": "bf16", "calls": 0}

    def wrapped(module, query, key, value, attention_mask, **kwargs):
        state["calls"] += 1
        query, key, value = _fake_quant(state["scheme"], query, key, value)
        return sdpa(module, query, key, value, attention_mask, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = wrapped
    return state


@torch.no_grad()
def _logprobs(model, window, cont_len):
    out = model(input_ids=window[None], use_cache=False, logits_to_keep=cont_len)
    return out.logits[0].float().log_softmax(-1)


def _run(*, model, state, windows, prefix_len, cont_len, schemes):
    per_scheme = {s: [] for s in schemes if s != "bf16"}
    num_layers = model.config.num_hidden_layers
    for idx, window in enumerate(windows):
        t0 = time.time()
        window = window[: prefix_len + cont_len].cuda()
        cont = window[prefix_len:]
        state["scheme"], state["calls"] = "bf16", 0
        ref = _logprobs(model, window, cont_len)
        if state["calls"] != num_layers:
            raise SystemExit(
                f"attention wrapper ran {state['calls']} times for {num_layers} "
                "layers; the sdpa hook is not active in this transformers version"
            )
        for scheme in per_scheme:
            state["scheme"] = scheme
            logp = _logprobs(model, window, cont_len)
            per_scheme[scheme].append(m1._compare(ref_logp=ref, q_logp=logp, cont=cont))
        print(
            f"  prefix {prefix_len} sample {idx}: {time.time() - t0:.1f}s", flush=True
        )
    return {s: _aggregate(v) for s, v in per_scheme.items()}


def _aggregate(rows):
    keys = rows[0].keys()
    out = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    out["kl_max"] = max(r["kl_max"] for r in rows)
    return out


def _render(result):
    lines = [
        f"# M10 Q-int8 error: {result['label']}",
        "",
        f"- Model `{result['env']['model']}`; {result['env']['gpu']}; torch "
        f"{result['env']['torch']}, transformers {result['env']['transformers']}",
        f"- Corpus: {result['corpus']['files']} files, {result['corpus']['tokens']} "
        f"tokens; last {result['cont_len']} positions scored per window",
        "- Every layer reads quantize-dequantize Q/K/V (whole window, chunk_q-like); "
        "KL is KL(bf16 || scheme) of the next-token distribution.",
        "",
    ]
    for prefix_len, by_scheme in result["by_prefix"].items():
        n = result["windows"][prefix_len]
        lines += [
            f"## Prefix {prefix_len} ({n} windows)",
            "",
            "| scheme | KL mean | KL max | top-1 agree | dNLL |",
            "|---|---:|---:|---:|---:|",
        ]
        for scheme, m in by_scheme.items():
            lines.append(
                f"| {scheme} | {m['kl']:.3g} | {m['kl_max']:.3g} "
                f"| {100 * m['top1']:.2f}% | {m['dnll']:+.4f} |"
            )
        pairs = (("int8kv", "int8kv_q8"), ("int4kv", "int4kv_q8"))
        notes = []
        for kv, kvq in pairs:
            if kv in by_scheme and kvq in by_scheme and by_scheme[kv]["kl"] > 0:
                ratio = by_scheme[kvq]["kl"] / by_scheme[kv]["kl"]
                notes.append(f"`{kvq}` / `{kv}` KL = {ratio:.2f}x")
        if notes:
            lines += ["", "- " + "; ".join(notes)]
        lines.append("")
    return "\n".join(lines)


def _parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", required=True, help="HF repo id or local directory")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prefix-lens", default="4096,16384")
    p.add_argument("--cont-len", type=int, default=128)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--long-samples", type=int, default=4)
    p.add_argument("--schemes", default=",".join(SCHEMES))
    p.add_argument("--corpus-glob", default="docs/docs/**/*.mdx")
    return p.parse_args()


def main():
    args = _parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prefix_lens = [int(x) for x in args.prefix_lens.split(",")]
    schemes = [s for s in args.schemes.split(",") if s]
    if "bf16" not in schemes:
        schemes.insert(0, "bf16")
    args.out.mkdir(parents=True, exist_ok=True)

    state = _install_wrapper()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    ).eval()
    # Same windows as M1 for the same arguments.
    windows, corpus = m1._load_windows(
        tokenizer=tokenizer,
        corpus_glob=args.corpus_glob,
        window_len=max(prefix_lens) + args.cont_len,
        count=args.samples,
    )
    result = {
        "label": args.label,
        "env": m1._env_info(args.model),
        "corpus": corpus,
        "cont_len": args.cont_len,
        "windows": {},
        "by_prefix": {},
    }
    for prefix_len in prefix_lens:
        print(f"prefix {prefix_len}", flush=True)
        use = windows if prefix_len <= 4096 else windows[: args.long_samples]
        result["windows"][str(prefix_len)] = len(use)
        result["by_prefix"][str(prefix_len)] = _run(
            model=model,
            state=state,
            windows=use,
            prefix_len=prefix_len,
            cont_len=args.cont_len,
            schemes=schemes,
        )
        torch.cuda.empty_cache()
    (args.out / f"qerr_{args.label}.json").write_text(json.dumps(result, indent=1))
    (args.out / f"qerr_{args.label}.md").write_text(_render(result))
    print(_render(result))


if __name__ == "__main__":
    main()
