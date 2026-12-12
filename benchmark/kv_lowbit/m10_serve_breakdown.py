"""M10 pre-check: split end-to-end serving throughput into decode and prefill.

Reads an m0_bench output directory (runs.jsonl plus servers/<config>.log) and,
for every serving run, estimates:

  decode-only tok/s (ITL)  concurrency / median ITL
  decode-only tok/s (log)  median "gen throughput" of the server's Decode batch
                           log lines inside the run window that have
                           #running-req == concurrency, #queue-req == 0 and no
                           Prefill batch line since the previous Decode line
  prefill share (est.)     1 - (num_prompts / concurrency) * output_len * ITL
                           / duration; an upper bound, since ramp-up and drain
                           steps run with fewer requests and take less time

and the same ratios against a baseline config (default sglang-bf16-triton),
pairing each config's runs with the baseline's in order of concurrency.

Pure Python; no GPU needed.

Example:
  python benchmark/kv_lowbit/m10_serve_breakdown.py --serve-dir "$OUT/serve"
"""

import argparse
import json
import re
import statistics
from datetime import datetime, timedelta
from pathlib import Path

_LINE = re.compile(
    r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] (Decode|Prefill) batch[.,](.*)$"
)
_FIELD = re.compile(r"(#running-req|#queue-req|gen throughput \(token/s\)): ([\d.]+)")
_TIME_FMT = "%Y-%m-%d %H:%M:%S"


def _runs(serve_dir):
    rows = []
    for line in (serve_dir / "runs.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            row.get("status") == "ok"
            and row.get("median_itl_ms")
            and row.get("concurrency")
        ):
            rows.append(row)
    return rows


def _batch_lines(log_path):
    """(time, kind, fields) for every Decode / Prefill batch line, in file order."""
    if not log_path.exists():
        return []
    out = []
    for line in log_path.read_text(errors="ignore").splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        fields = {k: float(v) for k, v in _FIELD.findall(m.group(3))}
        out.append((datetime.strptime(m.group(1), _TIME_FMT), m.group(2), fields))
    return out


def _log_decode_tput(*, lines, start, end, concurrency):
    samples = []
    prev_kind = None
    for t, kind, fields in lines:
        clean = prev_kind == "Decode"
        prev_kind = kind
        if kind != "Decode" or not clean or not (start <= t <= end):
            continue
        if fields.get("#running-req") != concurrency or fields.get("#queue-req", 0):
            continue
        if "gen throughput (token/s)" in fields:
            samples.append(fields["gen throughput (token/s)"])
    return (statistics.median(samples), len(samples)) if samples else (None, 0)


def breakdown(serve_dir):
    logs = {}
    result = []
    for row in _runs(serve_dir):
        config = row["config"]
        if config not in logs:
            logs[config] = _batch_lines(serve_dir / "servers" / f"{config}.log")
        conc = row["concurrency"]
        itl_s = row["median_itl_ms"] / 1e3
        end = datetime.strptime(row["time"], _TIME_FMT)
        start = end - timedelta(seconds=row["duration"])
        log_tput, log_n = _log_decode_tput(
            lines=logs[config], start=start, end=end, concurrency=conc
        )
        decode_time = row["num_prompts"] / conc * row["output_len"] * itl_s
        result.append(
            {
                "config": config,
                "input_len": row["input_len"],
                "output_len": row["output_len"],
                "concurrency": conc,
                "num_prompts": row["num_prompts"],
                "duration_s": row["duration"],
                "e2e_out_tput": row["output_throughput"],
                "median_itl_ms": row["median_itl_ms"],
                "median_tpot_ms": row["median_tpot_ms"],
                "median_ttft_ms": row["median_ttft_ms"],
                "decode_tput_itl": conc / itl_s,
                "decode_tput_log": log_tput,
                "decode_log_samples": log_n,
                "prefill_share_est": max(0.0, 1.0 - decode_time / row["duration"]),
                "capacity_tokens": row.get("capacity_tokens"),
            }
        )
    return result


def _fmt(x, spec):
    return "-" if x is None else spec.format(x)


def render(rows, *, baseline):
    lines = [
        "# M10 serving breakdown: decode vs prefill",
        "",
        "- decode-only (ITL) = concurrency / median ITL; decode-only (log) = median "
        "server `gen throughput` over clean steady-state Decode log lines.",
        "- prefill share is an upper-bound estimate: "
        "1 - (prompts / concurrency) x output_len x ITL / duration.",
        "",
        "| config | in/out | conc | e2e out tok/s | decode-only tok/s (ITL) "
        "| decode-only tok/s (log, n) | median ITL ms | median TPOT ms "
        "| median TTFT ms | prefill share (est.) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['config']} | {r['input_len']}/{r['output_len']} | {r['concurrency']} "
            f"| {r['e2e_out_tput']:.1f} | {r['decode_tput_itl']:.0f} "
            f"| {_fmt(r['decode_tput_log'], '{:.0f}')} ({r['decode_log_samples']}) "
            f"| {r['median_itl_ms']:.2f} | {r['median_tpot_ms']:.2f} "
            f"| {r['median_ttft_ms']:.0f} | {100 * r['prefill_share_est']:.0f}% |"
        )

    by_config = {}
    for r in rows:
        by_config.setdefault(r["config"], []).append(r)
    for runs in by_config.values():
        runs.sort(key=lambda r: r["concurrency"])
    base_runs = by_config.get(baseline, [])
    ratio_lines = []
    for config, runs in by_config.items():
        if config == baseline:
            continue
        for r, b in zip(runs, base_runs):
            log_ratio = (
                r["decode_tput_log"] / b["decode_tput_log"]
                if r["decode_tput_log"] and b["decode_tput_log"]
                else None
            )
            ratio_lines.append(
                f"| {config} @ {r['concurrency']} vs {baseline} @ {b['concurrency']} "
                f"| {r['e2e_out_tput'] / b['e2e_out_tput']:.2f}x "
                f"| {r['decode_tput_itl'] / b['decode_tput_itl']:.2f}x "
                f"| {_fmt(log_ratio, '{:.2f}x')} "
                f"| {_fmt(r['capacity_tokens'] and b['capacity_tokens'] and r['capacity_tokens'] / b['capacity_tokens'], '{:.2f}x')} |"
            )
    if ratio_lines:
        lines += [
            "",
            f"## Ratios against {baseline}",
            "",
            "| pair | e2e out tok/s | decode-only (ITL) | decode-only (log) | KV capacity |",
            "|---|---:|---:|---:|---:|",
            *ratio_lines,
        ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--serve-dir", required=True, type=Path)
    p.add_argument("--baseline", default="sglang-bf16-triton")
    args = p.parse_args()
    rows = breakdown(args.serve_dir)
    (args.serve_dir / "breakdown.json").write_text(json.dumps(rows, indent=1))
    text = render(rows, baseline=args.baseline)
    (args.serve_dir / "breakdown.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
