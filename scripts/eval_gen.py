#!/usr/bin/env python3
"""True greedy autoregressive generation across the 13 completion benchmarks (Table 5, Appendix B.2).

Uses cached KV, causal short-convolution buffers, and previous-token feedback states so each generated token executes
a single forward pass. One model at a time, sharded over GPUs, then merged.

  python scripts/eval_gen.py --models <run>:<kind>[,...] --shape d1024 --mode fused2 --gpus 8

The bundle is the one `scripts/prepare_bench.py` writes; point `BENCH_BUNDLE` at it (see README.md).
"""
from __future__ import annotations

import os

import _bootstrap  # noqa: F401

from alf import cli


def main() -> int:
    ap = cli.parser(__doc__)
    ap.add_argument("--mode", choices=("soft", "soft1", "fused2"), default="fused2",
                    help="prompt prefill mode: fused2 (2-pass feedback), soft (1-pass plain), soft1 (1-pass + last prompt token)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-per-task", type=int, default=-1, help="-1 = the suite's own cap; a smaller K for a smoke run")
    ap.add_argument("--bundle", default=None, help="default: $BENCH_BUNDLE")
    ap.add_argument("--tasks", default="", help="comma-separated task names (default: all 13 completion tasks)")
    ap.add_argument("--no-selftest", action="store_true", help="skip the shard-0 cached-vs-uncached equivalence check")
    ap.add_argument("--bench-timing", action="store_true", help="also run fixed-shape prefill/decode timing microbenchmarks")
    args = ap.parse_args()
    bundle = args.bundle or os.environ.get("BENCH_BUNDLE", "")
    if not bundle and not args.list_kinds:
        raise SystemExit("set BENCH_BUNDLE (or pass --bundle) to a bundle from scripts/prepare_bench.py; see README.md")

    def extra(_kind):
        out = [
            "--mode", args.mode,
            "--batch-size", str(args.batch_size),
            "--max-new-tokens", str(args.max_new_tokens),
            "--max-per-task", str(args.max_per_task),
            "--bundle", bundle,
        ]
        if args.tasks:
            out += ["--tasks", args.tasks]
        if not args.no_selftest:
            out += ["--selftest"]
        if args.bench_timing:
            out += ["--bench-timing"]
        return out

    return cli.sharded(args, "gen", "alf.eval.gen", extra)


if __name__ == "__main__":
    raise SystemExit(main())
