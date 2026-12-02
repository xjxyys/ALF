#!/usr/bin/env python3
"""True greedy autoregressive generation evaluation with exact KV-cache, ShortConv, and feedback-state caching.

Evaluates standard-residual Marin MoE checkpoints (`standard`, `standard-fbt`, `standard-alf`, `standard-nearest4`,
and compatible standard-residual ablations) across the 13 completion benchmarks of Table 4 using single-pass greedy
autoregressive decoding (Table 5 and Appendix B.2). Each generated token executes one forward pass using cached keys,
values, causal short-convolution buffers, and the completed previous token's feedback states.

Prefill / decode modes (`--mode`):
  - soft:   1-pass plain prompt prefill (positions 0..L-1, no feedback on the prompt), then single-pass feedback
            decoding starting from the first generated token. The plain backbone ignores feedback everywhere.
  - soft1:  1-pass plain prompt prefill on 0..L-2, then one single-token feedback decode step on the final prompt
            token (position L-1) so the first generated token also reads feedback, followed by single-pass decoding.
  - fused2: 2-pass parallel Jacobi feedback prefill on 0..L-1, then single-pass feedback decoding.

Equivalence self-test (`--selftest`):
  Verifies on shard 0 that cached prefill-plus-decode logits match uncached full-sequence reference forward passes
  (`gm.Transformer.__call__` for the plain backbone, `StdResTransformer.run_passes` for feedback models) before
  running the benchmark.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import string
import time
from pathlib import Path

import numpy as np

from alf.eval.downstream import (
    FEWSHOT_SEED,
    MarinBatchTokenizer,
    load_bundle,
    resolve_step,
    task_pool,
)

BUNDLE = os.environ.get("BENCH_BUNDLE", "")
TASKS_13 = (
    # Knowledge (5)
    "triviaqa",
    "nq",
    "webq",
    "jeopardy",
    "bigbench_qa_wikidata",
    # Reading comprehension (6)
    "lambada_openai",
    "squad",
    "squadv2",
    "tydiqa_goldp",
    "coqa",
    "drop",
    # Mathematics (2)
    "asdiv",
    "mawps",
)
TASK_DOMAIN = {
    "triviaqa": "knowledge",
    "nq": "knowledge",
    "webq": "knowledge",
    "jeopardy": "knowledge",
    "bigbench_qa_wikidata": "knowledge",
    "lambada_openai": "reading_comprehension",
    "squad": "reading_comprehension",
    "squadv2": "reading_comprehension",
    "tydiqa_goldp": "reading_comprehension",
    "coqa": "reading_comprehension",
    "drop": "reading_comprehension",
    "asdiv": "mathematics",
    "mawps": "mathematics",
}
PROMPT_BUCKETS = (256, 512, 1024, 2048, 4096)

# ---------------------------------------------------------------------------
# Text normalization & downstream generation scoring
# ---------------------------------------------------------------------------

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_SET = set(string.punctuation) | {"\u201c", "\u201d", "\u2018", "\u2019", "\u2014", "\u2013", "\u2026"}
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def normalize_answer(s: str) -> str:
    """SQuAD-style answer normalization (lowercase, strip punctuation and articles, collapse whitespace)."""
    s = s.lower()
    s = "".join(ch if ch not in _PUNCT_SET else " " for ch in s)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt = normalize_answer(pred).split()
    gt = normalize_answer(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = collections.Counter(pt) & collections.Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pt)
    rec = num_same / len(gt)
    return 2.0 * prec * rec / (prec + rec)


def _try_float(s: str) -> float | None:
    s = s.strip().replace(",", "")
    if not s:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _extract_first_number(s: str) -> float | None:
    m = _NUM_RE.search(s)
    if not m:
        return None
    return _try_float(m.group(0))


def extract_prediction(task_name: str, raw_text: str) -> str:
    """Apply stop-rule truncation to raw generated continuation."""
    if task_name == "lambada_openai":
        # 0-shot single-word completion: take the first whitespace-delimited token
        s = raw_text.lstrip()
        if not s:
            return ""
        first = s.split()[0]
        return first.strip(".,!?;:\"'()[]{}\u201c\u201d\u2018\u2019\u2014\u2013")
    # Few-shot QA / RC / Math: examples are separated by blank lines, so stop at the first newline
    line = raw_text.split("\n", 1)[0]
    return line.strip()


def score_prediction(
    task_name: str,
    raw_text: str,
    gen_ids: list[int],
    gold_text: str,
    gold_ids: list[int],
    eos_id: int | None,
) -> dict:
    """Compute generation metrics for one example (normalized EM, numeric math EM, token F1, strict EM, token prefix)."""
    eff_ids = gen_ids
    if eos_id is not None and eos_id in gen_ids:
        eff_ids = gen_ids[: gen_ids.index(eos_id)]
    pred = extract_prediction(task_name, raw_text)
    gold_clean = gold_text.strip()

    em_strict = int(pred == gold_clean)
    norm_p = normalize_answer(pred)
    norm_g = normalize_answer(gold_clean)
    em_norm = int(norm_p == norm_g and len(norm_g) > 0)
    f1 = token_f1(pred, gold_clean)

    # Numeric equivalence for math tasks (ASDiv, MAWPS) when the reference is numeric
    math_em = em_norm
    if task_name in ("asdiv", "mawps"):
        gv = _try_float(gold_clean)
        if gv is not None:
            pv = _try_float(pred)
            if pv is None:
                pv = _extract_first_number(pred)
            if pv is not None and abs(pv - gv) <= 1e-6 * max(1.0, abs(gv)):
                math_em = 1

    # Exact greedy token-ID prefix match against tokenized reference continuation
    k = len(gold_ids)
    tok_prefix = int(len(eff_ids) >= k and eff_ids[:k] == gold_ids)

    return {
        "em_norm": em_norm,
        "em_primary": math_em if task_name in ("asdiv", "mawps") else em_norm,
        "f1": round(f1, 6),
        "em_strict": em_strict,
        "tok_prefix": tok_prefix,
        "pred": pred,
        "gold": gold_clean,
        "gen_len": len(eff_ids),
    }


# ---------------------------------------------------------------------------
# Prompt construction (identical to alf.eval.downstream)
# ---------------------------------------------------------------------------

def build_prompt_example(tokenizer, indexed: list, index: int, task: dict, delimiter: str, max_len: int):
    """Build exact prompt token IDs, gold continuation token IDs, and gold text (no truncation)."""
    from alf.vendor import core_eval

    kind, shots = task["task_type"], task["fewshot"]
    if kind != "language_modeling":
        raise ValueError(f"alf.eval.gen only supports completion/LM tasks, got {kind!r} for {task['name']}")
    candidates = [i for i in range(len(indexed)) if i != index]
    chosen = random.Random(FEWSHOT_SEED + index).sample(candidates, shots)
    item = indexed[index][1]
    prompts = core_eval.render_prompts_lm(item, delimiter, [indexed[i][1] for i in chosen])
    tokens, starts, ends = core_eval.batch_sequences_lm(tokenizer, prompts)
    full_seq = tokens[0]
    s, e = starts[0], ends[0]
    if len(full_seq) > max_len:
        raise ValueError(f"{task['name']} item {index}: {len(full_seq)} tokens > {max_len} (no truncation)")
    prompt_ids = full_seq[:s]
    gold_ids = full_seq[s:e]
    return prompt_ids, gold_ids, item["continuation"]


# ---------------------------------------------------------------------------
# Exact JAX KV-cache + ShortConv + Feedback-State Engine
# ---------------------------------------------------------------------------

def build_engine(model, cfg, mode: str, bos_id: int):
    """Build JIT-compiled prefill and lax.scan single-pass decode functions."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P, reshard

    from alf import model as am
    import experiments.grug.moe_hero_ep.model as gm
    from levanter.grug.attention import align_kv_heads

    L = cfg.num_layers
    D = cfg.hidden_dim
    N = cfg.num_heads
    H = cfg.inferred_head_dim
    M = cfg.stored_kv_heads
    G = N // M
    W = cfg.sconv_kernel if cfg.sconv else 1
    sliding_window = cfg.sliding_window
    with jax.ensure_compile_time_eval():
        flags = [bool(x) for x in np.asarray(gm._long_layer_schedule(L, cfg.global_every))]

    is_stdres = isinstance(model, am.StdResTransformer)
    is_fbt = is_stdres and model.feedback_share == "fbt"
    is_alf = is_stdres and not is_fbt
    use_embed_inject = is_stdres and model.embed_inject != "none"
    win = am.parse_depth(model.feedback_depth)[1] if is_stdres else 0

    rotary_dim = H // 2
    half_rot = rotary_dim // 2
    inv_freq = 1.0 / (cfg.rope.theta ** (jnp.arange(0, half_rot, dtype=jnp.float32) / half_rot))

    def _rep(x):
        """Replicate sharding spec on a 1-device explicit mesh (zero-cost metadata op)."""
        return reshard(x, P(*((None,) * x.ndim)))

    def _repeat_kv(x, target_heads: int):
        """Expand grouped KV heads on axis -2 for 3D [B, Hkv, D] or 4D [B, S, Hkv, D]."""
        hkv = x.shape[-2]
        if hkv == target_heads:
            return x
        rep = target_heads // hkv
        return jnp.broadcast_to(x[..., :, None, :], (*x.shape[:-2], hkv, rep, x.shape[-1])).reshape(
            *x.shape[:-2], target_heads, x.shape[-1]
        )

    def _gather_sconv_buf(x, prefill_lens):
        """Extract [B, W-1, C] rolling buffer ending at prefill_lens[b] - 1 (oldest -> newest)."""
        x_r = _rep(x)
        B = x_r.shape[0]
        x_pad = jnp.pad(x_r, ((0, 0), (W - 1, 0), (0, 0)))
        idx = _rep(prefill_lens)[:, None] + jnp.arange(W - 1, dtype=jnp.int32)[None, :]
        return x_pad[jnp.arange(B, dtype=jnp.int32)[:, None], idx]

    def _sconv_step(sconv, u, buf):
        """Exact 1-step causal ShortConv: u [B, C], buf [B, W-1, C] -> (out [B, C], new_buf [B, W-1, C])."""
        w = reshard(sconv.weight, P(None, None)).astype(jnp.float32)
        window = jnp.concatenate([buf, u[:, None, :]], axis=1)  # [B, W, C]
        out = jnp.einsum("bwc,wc->bc", window.astype(jnp.float32), w[::-1]).astype(u.dtype)
        return out, window[:, 1:, :]

    def _apply_half_rope_step(q, k, pos):
        """Exact single-token fused Half-RoPE matching gm._apply_rotary_embedding_fused."""
        B = pos.shape[0]
        angles = pos[:, None].astype(jnp.float32) * inv_freq[None, :]
        cos = jnp.cos(angles)
        sin = jnp.sin(angles)
        first = jnp.repeat(cos, 2, axis=-1)
        second = jnp.reshape(jnp.stack([-sin, sin], axis=-1), (B, rotary_dim))
        if rotary_dim < H:
            pad = H - rotary_dim
            first = jnp.concatenate([first, jnp.ones((B, pad), jnp.float32)], axis=-1)
            second = jnp.concatenate([second, jnp.zeros((B, pad), jnp.float32)], axis=-1)
        first = first[:, None, :]
        second = second[:, None, :]

        def _rot(x):
            dt = x.dtype
            flipped = jnp.flip(x.reshape(B, x.shape[1], H // 2, 2), axis=-1).reshape(x.shape)
            return (first * x + second * flipped).astype(dt)

        return _rot(q), _rot(k)

    def _logical_kv_static(proj, is_long: bool):
        """Match CausalSelfAttention._logical_kv for 3D or 4D KV tensors on a 1-device mesh."""
        if cfg.local_kv_heads is None or cfg.global_kv_heads is None:
            return proj
        nkv = cfg.global_kv_heads if is_long else cfg.local_kv_heads
        if nkv == M:
            return proj
        return _repeat_kv(proj[..., :nkv, :], M)

    def _prefill_attn_with_cache(block, h, layer_mask, is_long: bool, prefill_lens, cache_len: int):
        """Exact prefill attention branch, returning (attn_out, k_cache_layer, v_cache_layer, sc_k_buf, sc_attn_buf)."""
        attn = block.attn
        B, S, _ = h.shape
        x = block.attn_gated_norm(block.rms_attn(h))
        q_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_q)
        k_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_k)
        v_flat = jnp.einsum("bsh,hd->bsd", x, attn.w_v)

        sc_k_buf = None
        if attn.sconv_k is not None:
            sc_k_buf = _gather_sconv_buf(k_flat, prefill_lens)
            k_flat = attn.sconv_k(k_flat, None)

        q = jnp.reshape(q_flat, (B, S, N, H))
        k = jnp.reshape(k_flat, (B, S, M, H))
        v = jnp.reshape(v_flat, (B, S, M, H))
        k = _logical_kv_static(k, is_long)
        v = _logical_kv_static(v, is_long)

        q = gm.rms_norm(q)
        k = gm.rms_norm(k)
        if cfg.rope_fused:
            q, k = gm._apply_rotary_embedding_fused(
                q, k, seq_len=S, head_dim=H, rotary_dim=H // 2, rope=cfg.rope, disable_rope=is_long
            )
        else:
            if not is_long:
                half = H // 2
                qr, kr = gm.apply_rotary_embedding(q[..., :half], k[..., :half], seq_len=S, head_dim=half, rope=cfg.rope)
                q = jnp.concatenate([qr, q[..., half:]], axis=-1)
                k = jnp.concatenate([kr, k[..., half:]], axis=-1)

        # Save post-norm, post-RoPE K and logical V into [B, cache_len, M, H]
        k_buf = jnp.zeros((B, cache_len, M, H), dtype=k.dtype).at[:, :S].set(_rep(k))
        v_buf = jnp.zeros((B, cache_len, M, H), dtype=v.dtype).at[:, :S].set(_rep(v))

        q_scaled = q * cfg.qk_mult
        if is_long and cfg.qk_mult_long_scale != 1.0:
            q_scaled = q_scaled * cfg.qk_mult_long_scale

        attn_out = gm.attention(q_scaled, k, v, layer_mask, implementation=cfg.attention_implementation)
        aligned_v = reshard(align_kv_heads(v, num_q_heads=N), gm._partition_spec_of(attn_out) or P(gm._BATCH_AXES, None, None, "model"))
        dot = jnp.sum(attn_out * aligned_v, axis=-1, keepdims=True)
        v_norm_sq = jnp.sum(aligned_v * aligned_v, axis=-1, keepdims=True)
        attn_out = attn_out - (dot / (v_norm_sq + 1e-6)) * aligned_v
        gate = 2.0 * jax.nn.sigmoid(jnp.einsum("bsd,dn->bsn", x, attn.attn_gate))[..., None]
        attn_out = gate * attn_out
        attn_out = jnp.reshape(attn_out, (B, S, N * H), out_sharding=P(gm._BATCH_AXES, None, "model"))
        attn_out = jnp.einsum("bsh,hd->bsd", attn_out, attn.w_o, out_sharding=P(gm._BATCH_AXES, None, None))

        sc_attn_buf = None
        if block.sconv_attn is not None:
            sc_attn_buf = _gather_sconv_buf(attn_out, prefill_lens)
            attn_out = block.sconv_attn(attn_out, None)

        return attn_out, k_buf, v_buf, sc_k_buf, sc_attn_buf

    def _prefill_mlp_with_cache(block, h, layer_mask, prefill_lens):
        """Exact prefill MLP branch, returning (mlp_out, sc_mlp_buf)."""
        mlp_in = block.mlp_gated_norm(block.rms_mlp(h))
        token_valid = gm.token_validity_from_attention_mask(layer_mask, batch_size=h.shape[0], sequence_length=h.shape[1])
        out, _ = block.mlp(mlp_in, token_valid)
        if block.shared is not None:
            for shared_expert in block.shared:
                out = out + shared_expert(mlp_in, activation=gm.ActivationFunctionEnum.silu)
        sc_mlp_buf = None
        if block.sconv_mlp is not None:
            sc_mlp_buf = _gather_sconv_buf(out, prefill_lens)
            out = block.sconv_mlp(out, None)
        return out, sc_mlp_buf

    def _prefill_pass_with_cache(m, x_in, ctx, prev, prefill_lens, cache_len: int):
        """One full prefill pass capturing KV caches, ShortConv buffers, sublayer outputs, and top states."""
        flogit = None if (not is_stdres or m.frontier_logit is None) else m.frontier_logit.weight
        x = x_in
        k_caches, v_caches = [], []
        sc_k_bufs, sc_a_bufs, sc_m_bufs = [], [], []
        slots = []
        for i in range(L):
            block = am._layer_slice(m.stacked_blocks.stacked, i)
            is_long = flags[i]
            layer_mask = ctx["long_mask"].with_fa4_bounds(ctx["long_lb"] if is_long else ctx["short_lb"], ctx["valid"])
            h_attn = x if prev is None else am.residual_mix(2 * i, x, prev, flogit, win)
            attn_out, kb, vb, sc_k, sc_a = _prefill_attn_with_cache(block, h_attn, layer_mask, is_long, prefill_lens, cache_len)
            x = x + attn_out
            h_mlp = x if prev is None else am.residual_mix(2 * i + 1, x, prev, flogit, win)
            mlp_out, sc_m = _prefill_mlp_with_cache(block, h_mlp, layer_mask, prefill_lens)
            x = x + mlp_out
            k_caches.append(kb)
            v_caches.append(vb)
            sc_k_bufs.append(sc_k)
            sc_a_bufs.append(sc_a)
            sc_m_bufs.append(sc_m)
            slots.append(attn_out)
            slots.append(mlp_out)
        out = m.final_gated_norm(m.final_norm(x))
        # Determine top state matching StdResTransformer._top_state / _fbt_input
        if is_stdres and m.embed_inject in am.PLAIN_INJECTS:
            if m.embed_inject_src <= 0:
                top_seq = x
            else:
                top_seq = x_in
                for s in slots[: 2 * m.embed_inject_src]:
                    top_seq = top_seq + s
        else:
            top_seq = out
        return out, top_seq, slots, (
            jnp.stack(k_caches, axis=0),
            jnp.stack(v_caches, axis=0),
            None if sc_k_bufs[0] is None else jnp.stack(sc_k_bufs, axis=0),
            None if sc_a_bufs[0] is None else jnp.stack(sc_a_bufs, axis=0),
            None if sc_m_bufs[0] is None else jnp.stack(sc_m_bufs, axis=0),
        )

    def _prefill_context(token_ids):
        b, s = token_ids.shape
        short_mask = gm.AttentionMask(is_causal=True, sliding_window=sliding_window, segment_ids=None)
        long_mask = gm.AttentionMask(is_causal=True, sliding_window=None, segment_ids=None)
        long_lb, valid = gm.fa4_cute_segment_bounds(long_mask, batch_size=b, seq_len=s, sliding_window=None)
        short_lb, _ = gm.fa4_cute_segment_bounds(short_mask, batch_size=b, seq_len=s, sliding_window=sliding_window)
        start = jnp.broadcast_to(jnp.arange(s)[None, :] == 0, (b, s))
        if bos_id >= 0:
            start = start | (token_ids == bos_id)
        return {
            "long_mask": long_mask,
            "long_lb": long_lb,
            "short_lb": short_lb,
            "valid": valid,
            "flags": flags,
            "policy": None,
            "fb_valid": ~start,
        }

    def _decode_step_fn(m, carry, _unused):
        """Exact single-token decode step inside lax.scan (1 pass per token, exact cross-position recurrence)."""
        tok, pos, k_cache, v_cache, sc_k, sc_a, sc_m, prev_slots, prev_top = carry
        B = tok.shape[0]
        C = k_cache.shape[2]
        batch_idx = jnp.arange(B, dtype=jnp.int32)
        pos_safe = jnp.minimum(pos, C - 1)
        tok_2d = tok[:, None]  # [B, 1]

        e = _rep(gm._embedding_gather(m.token_embed, tok_2d))  # [B, 1, D]
        x0 = _rep(m.embed_gated_norm(m.embed_norm(e)))  # [B, 1, D]
        dtype = x0.dtype
        fb_valid = (pos > 0) & (tok != bos_id)  # [B]

        # Input fusion (FBT) or additive input injection (ALF / standalone top-state injection)
        if is_fbt:
            def _rms_norm32(z):
                z32 = z.astype(jnp.float32)
                return z32 * jax.lax.rsqrt(jnp.mean(jnp.square(z32), axis=-1, keepdims=True) + am.ATTN_RES_EPS)

            h_in = prev_top[:, None, :]  # [B, 1, D]
            val = jnp.einsum("btd,de->bte", h_in.astype(dtype), m.fbt_state_proj.weight.astype(dtype))
            gate = jnp.einsum("btd,de->bte", _rms_norm32(e).astype(dtype), m.fbt_token_gate.weight.astype(dtype))
            fused = _rms_norm32(val.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(dtype)
            if m.fbt_input_norm == "embed":
                fused = _rep(m.embed_gated_norm(m.embed_norm(fused))).astype(dtype)
            elif m.fbt_input_norm == "match":
                x32 = x0.astype(jnp.float32)
                scale = jnp.sqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + am.ATTN_RES_EPS)
                fused = (fused.astype(jnp.float32) * scale).astype(dtype)
            x_in = jnp.where(fb_valid[:, None, None], fused, x0)
        elif use_embed_inject:
            h32 = prev_top[:, None, :].astype(jnp.float32)
            rms_h = jnp.sqrt(jnp.mean(jnp.square(h32), axis=-1, keepdims=True) + am.ATTN_RES_EPS)
            normed = (h32 / rms_h).astype(dtype)
            u = jnp.einsum("btd,de->bte", normed, m.embed_inject_proj.weight.astype(dtype))
            if m.embed_inject in ("plain", "plainonly"):
                delta = (u.astype(jnp.float32) * m.embed_inject_scale).astype(dtype)
                x_in = x0 + jnp.where(fb_valid[:, None, None], delta, jnp.zeros_like(delta))
            else:
                u = u * (1.0 / math.sqrt(D))
                if m.embed_inject == "embed":
                    rms_e = jnp.sqrt(jnp.mean(jnp.square(e.astype(jnp.float32)), axis=-1, keepdims=True) + am.ATTN_RES_EPS)
                    mixed = e.astype(jnp.float32) + u.astype(jnp.float32) * rms_e
                    x_in = jnp.where(
                        fb_valid[:, None, None],
                        _rep(m.embed_gated_norm(m.embed_norm(mixed.astype(e.dtype)))).astype(dtype),
                        x0,
                    )
                else:
                    rms_x = jnp.sqrt(jnp.mean(jnp.square(x0.astype(jnp.float32)), axis=-1, keepdims=True) + am.ATTN_RES_EPS)
                    delta = (u.astype(jnp.float32) * rms_x).astype(dtype)
                    x_in = x0 + jnp.where(fb_valid[:, None, None], delta, jnp.zeros_like(delta))
        else:
            x_in = x0

        # Precompute sublayer feedback maps and depth-attention scores for this token
        prev = None
        if is_alf and m.embed_inject not in ("only", "plainonly"):
            pv = prev_slots[:, None, :, :] * fb_valid[:, None, None, None].astype(dtype)  # [B, 1, 2L, D]
            if m.frontier_down is not None:
                pv = jnp.einsum("btsd,dr->btsr", pv, m.frontier_down.weight.astype(dtype))
                pv = jnp.einsum("btsr,rd->btsd", pv, m.frontier_up.weight.astype(dtype))
            if m.feedback_proj in ("source", "slot"):
                pv = m._source_maps(pv, P(None, None, None, None))
            if m.feedback_query_kind == "uniform":
                ps = None
            else:
                fq = m.attnres_query.weight[: 2 * L] if m.feedback_query_kind == "shared" else m.frontier_query.weight
                ps = am.slot_scores(pv, fq, D * am.ATTN_RES_EPS)
                if m.feedback_depth == "top":
                    n_mix = 2 * L
                    s_idx = jnp.arange(n_mix)[:, None]
                    j_idx = jnp.arange(n_mix)[None, :]
                    keep = s_idx >= jnp.maximum(j_idx, n_mix - 2)
                    ps = jnp.where(keep, ps, jnp.asarray(-jnp.inf, ps.dtype))
            prev = (pv, fb_valid[:, None], ps)

        flogit = None if (not is_stdres or m.frontier_logit is None) else m.frontier_logit.weight
        x = x_in
        k_idx = jnp.arange(C, dtype=jnp.int32)[None, :]  # [1, C]
        valid_global = k_idx <= pos_safe[:, None]  # [B, C]
        valid_local = valid_global & (k_idx >= (pos_safe[:, None] - (sliding_window - 1)))  # [B, C]
        token_valid_1 = jnp.ones((B, 1), dtype=jnp.bool_)

        new_k_caches, new_v_caches = [], []
        new_sc_k, new_sc_a, new_sc_m = [], [], []
        new_slots = []
        inv_sqrt_h = 1.0 / math.sqrt(H)

        for i in range(L):
            block = am._layer_slice(m.stacked_blocks.stacked, i)
            attn = block.attn
            is_long = flags[i]

            # --- Attention sublayer ---
            h_attn = x if prev is None else am.residual_mix(2 * i, x, prev, flogit, win)
            attn_in = _rep(block.attn_gated_norm(block.rms_attn(h_attn)))  # [B, 1, D]
            attn_in_1 = attn_in[:, 0, :]  # [B, D]

            q_flat = jnp.einsum("bd,dh->bh", attn_in_1, _rep(attn.w_q))
            k_flat = jnp.einsum("bd,dh->bh", attn_in_1, _rep(attn.w_k))
            v_flat = jnp.einsum("bd,dh->bh", attn_in_1, _rep(attn.w_v))

            if attn.sconv_k is not None:
                k_flat, sc_k_i = _sconv_step(attn.sconv_k, k_flat, sc_k[i])
                new_sc_k.append(sc_k_i)

            q = jnp.reshape(q_flat, (B, N, H))
            k = jnp.reshape(k_flat, (B, M, H))
            v = jnp.reshape(v_flat, (B, M, H))
            k = _rep(_logical_kv_static(k, is_long))
            v = _rep(_logical_kv_static(v, is_long))

            q = gm.rms_norm(q)
            k = gm.rms_norm(k)
            if not is_long:
                q, k = _apply_half_rope_step(q, k, pos_safe)

            k_layer = k_cache[i].at[batch_idx, pos_safe].set(k)  # [B, C, M, H]
            v_layer = v_cache[i].at[batch_idx, pos_safe].set(v)  # [B, C, M, H]
            new_k_caches.append(k_layer)
            new_v_caches.append(v_layer)

            q_scaled = q * cfg.qk_mult
            if is_long and cfg.qk_mult_long_scale != 1.0:
                q_scaled = q_scaled * cfg.qk_mult_long_scale

            # Grouped-query attention over cache [B, C, M, H] without duplicating KV heads
            q_g = jnp.reshape(q_scaled * inv_sqrt_h, (B, M, G, H))
            scores = jnp.einsum("bmgd,bcmd->bmgc", q_g, k_layer, preferred_element_type=jnp.float32)
            v_mask = valid_global if is_long else valid_local
            scores = jnp.where(v_mask[:, None, None, :], scores, jnp.asarray(-1e9, jnp.float32))
            weights = jax.nn.softmax(scores, axis=-1).astype(v_layer.dtype)
            attn_out = jnp.einsum("bmgc,bcmd->bmgd", weights, v_layer)
            attn_out = jnp.reshape(attn_out, (B, N, H))

            # Exclusive self-attention projection
            aligned_v = _repeat_kv(v, N)
            dot = jnp.sum(attn_out * aligned_v, axis=-1, keepdims=True)
            v_norm_sq = jnp.sum(aligned_v * aligned_v, axis=-1, keepdims=True)
            attn_out = attn_out - (dot / (v_norm_sq + 1e-6)) * aligned_v

            # Headwise sigmoid gate
            gate = 2.0 * jax.nn.sigmoid(jnp.einsum("bd,dn->bn", attn_in_1, _rep(attn.attn_gate)))[..., None]
            attn_out = gate * attn_out
            attn_out_flat = jnp.einsum("bh,hd->bd", jnp.reshape(attn_out, (B, N * H)), _rep(attn.w_o))

            if block.sconv_attn is not None:
                attn_out_flat, sc_a_i = _sconv_step(block.sconv_attn, attn_out_flat, sc_a[i])
                new_sc_a.append(sc_a_i)

            attn_out_3d = attn_out_flat[:, None, :]
            x = x + attn_out_3d

            # --- MLP sublayer ---
            h_mlp = x if prev is None else am.residual_mix(2 * i + 1, x, prev, flogit, win)
            mlp_in = reshard(block.mlp_gated_norm(block.rms_mlp(h_mlp)), P(gm._BATCH_AXES, None, None))
            mlp_out, _ = block.mlp(mlp_in, reshard(token_valid_1, P(gm._BATCH_AXES, None)))
            if block.shared is not None:
                for shared_expert in block.shared:
                    mlp_out = mlp_out + shared_expert(mlp_in, activation=gm.ActivationFunctionEnum.silu)
            mlp_out_flat = _rep(mlp_out)[:, 0, :]
            if block.sconv_mlp is not None:
                mlp_out_flat, sc_m_i = _sconv_step(block.sconv_mlp, mlp_out_flat, sc_m[i])
                new_sc_m.append(sc_m_i)

            mlp_out_3d = mlp_out_flat[:, None, :]
            x = x + mlp_out_3d
            new_slots.append(attn_out_flat)
            new_slots.append(mlp_out_flat)

        out = _rep(m.final_gated_norm(m.final_norm(x[:, 0, :])))  # [B, D]
        logits = jnp.einsum("bd,dv->bv", out, _rep(m.output_proj).astype(out.dtype), preferred_element_type=jnp.float32)
        next_tok = jnp.argmax(logits, axis=-1).astype(jnp.int32)

        if is_stdres and m.embed_inject in am.PLAIN_INJECTS:
            if m.embed_inject_src <= 0:
                next_top = x[:, 0, :]
            else:
                next_top = x_in[:, 0, :]
                for s_t in new_slots[: 2 * m.embed_inject_src]:
                    next_top = next_top + s_t
        else:
            next_top = out

        next_slots = jnp.stack(new_slots, axis=1)  # [B, 2L, D]
        next_carry = (
            next_tok,
            pos + 1,
            jnp.stack(new_k_caches, axis=0),
            jnp.stack(new_v_caches, axis=0),
            None if not new_sc_k else jnp.stack(new_sc_k, axis=0),
            None if not new_sc_a else jnp.stack(new_sc_a, axis=0),
            None if not new_sc_m else jnp.stack(new_sc_m, axis=0),
            next_slots,
            next_top,
        )
        return next_carry, (next_tok, logits)

    def _prefill_impl(m, tokens, prompt_lens, cache_len: int):
        B = tokens.shape[0]
        batch_idx = jnp.arange(B, dtype=jnp.int32)
        ctx = _prefill_context(tokens)
        e0 = gm._embedding_gather(m.token_embed, tokens)
        x0 = m.embed_gated_norm(m.embed_norm(e0))

        # For soft1 on feedback models: prefill tokens 0..L-2 plainly, then run 1 feedback decode step on L-1
        eff_mode = "soft" if (not is_stdres) else mode
        prefill_lens = (prompt_lens - 1) if eff_mode == "soft1" else prompt_lens

        if eff_mode == "fused2":
            out1, top1, slots1, _ = _prefill_pass_with_cache(m, x0, ctx, None, prefill_lens, cache_len)
            if is_fbt:
                x_in2 = m._fbt_input(tokens, x0, out1, ctx, train=False, pass_idx=0)
                prev2 = None
            else:
                x_in2 = m._embed_inject_input(tokens, x0, top1, ctx, train=False, pass_idx=0) if use_embed_inject else x0
                prev2 = None if m.embed_inject in ("only", "plainonly") else m.feedback_inputs(
                    slots1, ctx, train=False, token_ids=tokens, pass_idx=0
                )
            out, top_seq, slots, caches = _prefill_pass_with_cache(m, x_in2, ctx, prev2, prefill_lens, cache_len)
        else:
            out, top_seq, slots, caches = _prefill_pass_with_cache(m, x0, ctx, None, prefill_lens, cache_len)

        k_cache, v_cache, sc_k, sc_a, sc_m = caches
        last_idx = jnp.maximum(prefill_lens - 1, 0)
        slots_stacked = _rep(jnp.stack(slots, axis=2))  # [B, S, 2L, D]
        prev_slots = slots_stacked[batch_idx, last_idx]  # [B, 2L, D]
        prev_top = _rep(top_seq)[batch_idx, last_idx]  # [B, D]

        if eff_mode == "soft1":
            last_prompt_tok = _rep(tokens)[batch_idx, prompt_lens - 1]
            carry0 = (last_prompt_tok, _rep(prompt_lens - 1), k_cache, v_cache, sc_k, sc_a, sc_m, prev_slots, prev_top)
            carry1, (first_tok, first_logits) = _decode_step_fn(m, carry0, None)
            return carry1, first_tok, first_logits
        last_out = _rep(out)[batch_idx, last_idx]  # [B, D]
        first_logits = jnp.einsum(
            "bd,dv->bv", last_out, _rep(m.output_proj).astype(last_out.dtype), preferred_element_type=jnp.float32
        )
        first_tok = jnp.argmax(first_logits, axis=-1).astype(jnp.int32)
        carry1 = (first_tok, _rep(prefill_lens), k_cache, v_cache, sc_k, sc_a, sc_m, prev_slots, prev_top)
        return carry1, first_tok, first_logits

    @eqx.filter_jit
    def _jit_prefill(m, tokens, prompt_lens, cache_len: int):
        return _prefill_impl(m, tokens, prompt_lens, cache_len)

    @eqx.filter_jit
    def _jit_decode(m, carry, n_steps: int, return_logits: bool = False):
        if n_steps <= 0:
            B = carry[0].shape[0]
            empty_toks = jnp.zeros((B, 0), dtype=jnp.int32)
            empty_logits = jnp.zeros((B, 0, cfg.vocab_size), dtype=jnp.float32) if return_logits else None
            return carry, empty_toks, empty_logits

        def _body(c, _):
            nc, (nt, lg) = _decode_step_fn(m, c, None)
            return nc, (nt, lg if return_logits else jnp.zeros((1,), dtype=jnp.float32))

        final_carry, (toks_t, logits_t) = jax.lax.scan(_body, carry, None, length=n_steps)
        toks = jnp.transpose(toks_t, (1, 0))  # [B, n_steps]
        logits = jnp.transpose(logits_t, (1, 0, 2)) if return_logits else None
        return final_carry, toks, logits

    def run_prefill(tokens, prompt_lens, cache_len: int):
        return _jit_prefill(model, tokens, prompt_lens, cache_len)

    def run_decode(carry, n_steps: int, return_logits: bool = False):
        return _jit_decode(model, carry, n_steps, return_logits)

    def generate_batch(tokens_np: np.ndarray, prompt_lens_np: np.ndarray, cache_len: int, n_new: int):
        """Return (gen_ids [B, n_new] np.int32, prefill_s, decode_s)."""
        tok_j = jnp.asarray(tokens_np, dtype=jnp.int32)
        plen_j = jnp.asarray(prompt_lens_np, dtype=jnp.int32)

        t0 = time.perf_counter()
        carry, first_tok, _ = run_prefill(tok_j, plen_j, cache_len)
        jax.block_until_ready(first_tok)
        t1 = time.perf_counter()

        if n_new > 1:
            _, rest_toks, _ = run_decode(carry, n_new - 1, False)
            jax.block_until_ready(rest_toks)
            t2 = time.perf_counter()
            gen = np.concatenate([np.asarray(first_tok)[:, None], np.asarray(rest_toks)], axis=1)
        else:
            t2 = t1
            gen = np.asarray(first_tok)[:, None]
        return gen, (t1 - t0), (t2 - t1)

    return run_prefill, run_decode, generate_batch


# ---------------------------------------------------------------------------
# Strict Equivalence Self-Test (KV-cache decode vs exact uncached reference)
# ---------------------------------------------------------------------------

def run_selftest(model, variant: str, mode: str, bos_id: int, run_prefill, run_decode) -> dict:
    """Verify numerical equivalence between cached incremental decode and uncached full-sequence references."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from alf import model as am
    import experiments.grug.moe_hero_ep.model as gm

    rng = np.random.RandomState(42)
    B, G_len = 2, 6
    # Two rows with different prompt lengths (13 and 19) to exercise heterogeneous batching
    prompt_lens = np.array([13, 19], dtype=np.int32)
    prompt_buf = np.full((B, 32), bos_id, dtype=np.int32)
    for b in range(B):
        prompt_buf[b, 0] = bos_id
        prompt_buf[b, 1 : prompt_lens[b]] = rng.randint(10, 5000, size=int(prompt_lens[b]) - 1)

    cache_len = 64
    carry, first_tok, first_logits = run_prefill(jnp.asarray(prompt_buf), jnp.asarray(prompt_lens), cache_len)
    _, rest_toks, rest_logits = run_decode(carry, G_len - 1, True)
    jax.block_until_ready(rest_logits)

    gen_ids = np.concatenate([np.asarray(first_tok)[:, None], np.asarray(rest_toks)], axis=1)  # [B, G_len]
    cached_logits = np.concatenate(
        [np.asarray(first_logits, np.float32)[:, None, :], np.asarray(rest_logits, np.float32)], axis=1
    )  # [B, G_len, V]

    max_abs_diff = 0.0
    max_mean_diff = 0.0
    tok_matches = 0
    total_toks = B * G_len
    is_stdres = isinstance(model, am.StdResTransformer)

    @eqx.filter_jit
    def ref_std(m, seq):
        h = m(seq, mask=gm.AttentionMask.causal())[0]
        return jnp.einsum("bsh,hd->bsd", h, m.output_proj.astype(h.dtype), preferred_element_type=jnp.float32)

    @eqx.filter_jit
    def ref_fb(m, s_j, cm_j, n_passes: int, c_passes: int):
        h_list, _ = m.run_passes(
            s_j, gm.AttentionMask.causal(), n_passes, train=False, context=cm_j, context_passes=c_passes
        )
        h = h_list[-1]
        return jnp.einsum("bsh,hd->bsd", h, m.output_proj.astype(h.dtype), preferred_element_type=jnp.float32)

    for b in range(B):
        plen = int(prompt_lens[b])
        full_ids = np.concatenate([prompt_buf[b, :plen], gen_ids[b]])
        seq_len = 32
        seq = np.full((2, seq_len), bos_id, dtype=np.int32)
        seq[0, : len(full_ids)] = full_ids
        if not is_stdres:
            ref_lg = np.asarray(ref_std(model, jnp.asarray(seq)), np.float32)[0]
        else:
            c_passes = 2 if mode == "fused2" else 1
            shift = 1 if mode == "soft1" else 0
            n_passes = c_passes + G_len + shift + 1
            ctx_mask = np.broadcast_to((np.arange(seq_len)[None, :] < (plen - shift)), (2, seq_len)).copy()
            ref_lg = np.asarray(ref_fb(model, jnp.asarray(seq), jnp.asarray(ctx_mask), n_passes, c_passes), np.float32)[0]

        for g in range(G_len):
            pos_pred = plen - 1 + g
            adiff = np.abs(cached_logits[b, g] - ref_lg[pos_pred])
            max_abs_diff = max(max_abs_diff, float(np.max(adiff)))
            max_mean_diff = max(max_mean_diff, float(np.mean(adiff)))
            ref_top1 = int(np.argmax(ref_lg[pos_pred]))
            if ref_top1 == int(gen_ids[b, g]):
                tok_matches += 1

    ok = (max_mean_diff < 0.5) and (max_abs_diff < 2.0) and (tok_matches >= total_toks - 2)
    res = {
        "ok": ok,
        "max_mean_logit_diff": round(max_mean_diff, 6),
        "max_abs_logit_diff": round(max_abs_diff, 6),
        "token_match": f"{tok_matches}/{total_toks}",
        "variant": variant,
        "mode": mode,
    }
    print(
        f"[selftest] variant={variant} mode={mode}: ok={ok} mean_diff={max_mean_diff:.5f} "
        f"max_abs={max_abs_diff:.5f} tok_match={tok_matches}/{total_toks}",
        flush=True,
    )
    if not ok:
        raise SystemExit(f"SELFTEST FAILED: {res}")
    return res


# ---------------------------------------------------------------------------
# Controlled Inference Overhead Micro-Benchmark
# ---------------------------------------------------------------------------

def run_timing_bench(bos_id: int, run_prefill, run_decode, variant: str, mode: str) -> dict:
    """Measure prefill ms and decode ms/step after JIT warmup on fixed shapes."""
    import jax
    import jax.numpy as jnp

    rng = np.random.RandomState(123)
    configs = [
        (1, 512, 32),
        (1, 512, 128),
        (32, 512, 32),
        (32, 1024, 32),
    ]
    results = {}
    for B, P_len, G_len in configs:
        cache_len = P_len + G_len
        toks = rng.randint(10, 5000, size=(B, P_len)).astype(np.int32)
        toks[:, 0] = bos_id
        plens = np.full((B,), P_len, dtype=np.int32)
        tok_j = jnp.asarray(toks)
        plen_j = jnp.asarray(plens)

        for _ in range(2):
            c, ft, _ = run_prefill(tok_j, plen_j, cache_len)
            jax.block_until_ready(ft)
            _, rt, _ = run_decode(c, G_len - 1, False)
            jax.block_until_ready(rt)

        n_iters = 5
        pf_times, dec_times = [], []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            c, ft, _ = run_prefill(tok_j, plen_j, cache_len)
            jax.block_until_ready(ft)
            t1 = time.perf_counter()
            _, rt, _ = run_decode(c, G_len - 1, False)
            jax.block_until_ready(rt)
            t2 = time.perf_counter()
            pf_times.append(t1 - t0)
            dec_times.append(t2 - t1)

        pf_ms = float(np.median(pf_times) * 1000.0)
        dec_ms = float(np.median(dec_times) * 1000.0)
        steps_in_decode = G_len - 1
        ms_per_tok = dec_ms / max(steps_in_decode, 1)
        tok_per_s = (B * steps_in_decode) / max(dec_ms / 1000.0, 1e-9)
        key = f"B{B}_P{P_len}_G{G_len}"
        results[key] = {
            "batch": B,
            "prompt_len": P_len,
            "gen_len": G_len,
            "prefill_ms": round(pf_ms, 3),
            "decode_total_ms": round(dec_ms, 3),
            "decode_ms_per_step": round(ms_per_tok, 4),
            "decode_tok_per_s": round(tok_per_s, 1),
            "total_ms": round(pf_ms + dec_ms, 3),
        }
        print(
            f"[timing] {variant}/{mode} {key}: prefill={pf_ms:.2f}ms  decode={dec_ms:.2f}ms "
            f"({ms_per_tok:.3f}ms/step, {tok_per_s:.0f} tok/s)  total={pf_ms + dec_ms:.2f}ms",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Shard Runner & Merger
# ---------------------------------------------------------------------------

def choose_bucket(max_len: int, max_seq_len: int) -> int:
    for b in PROMPT_BUCKETS:
        if b >= max_len:
            return min(b, max_seq_len)
    return max_seq_len


def eval_task_shard(
    task: dict,
    indexed: list,
    delimiter: str,
    *,
    tokenizer,
    bos: int,
    eos: int | None,
    max_seq_len: int,
    max_new_tokens: int,
    batch_size: int,
    generate_batch,
    shard: int,
    num_shards: int,
):
    name = task["name"]
    pending = []
    for index in range(shard, len(indexed), num_shards):
        prompt_ids, gold_ids, gold_text = build_prompt_example(
            tokenizer, indexed, index, task, delimiter, max_seq_len
        )
        pending.append((index, indexed[index][0], prompt_ids, gold_ids, gold_text))

    # Sort by prompt length so every batch shares a tight bucket
    pending.sort(key=lambda e: len(e[2]))
    recs = {}
    pf_s_tot, dec_s_tot = 0.0, 0.0
    prompt_toks_tot, gen_toks_tot = 0, 0

    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        max_p = max(len(e[2]) for e in chunk)
        p_bucket = choose_bucket(max_p, max_seq_len)
        eff_new = min(max_new_tokens, max(1, max_seq_len - max_p))
        c_bucket = choose_bucket(max_p + eff_new, max_seq_len)
        if p_bucket > c_bucket:
            p_bucket = c_bucket

        padded = np.full((batch_size, p_bucket), bos, dtype=np.int32)
        plens = np.full((batch_size,), 2, dtype=np.int32)  # >= 2 for soft1 dummy rows
        for r, ex in enumerate(chunk):
            p_ids = ex[2]
            padded[r, : len(p_ids)] = p_ids
            plens[r] = len(p_ids)

        gen_mat, pf_s, dec_s = generate_batch(padded, plens, c_bucket, eff_new)
        pf_s_tot += pf_s
        dec_s_tot += dec_s
        prompt_toks_tot += sum(len(ex[2]) for ex in chunk)
        gen_toks_tot += len(chunk) * eff_new

        for r, (index, src_idx, prompt_ids, gold_ids, gold_text) in enumerate(chunk):
            g_ids = [int(x) for x in gen_mat[r].tolist()]
            eff_ids = g_ids[: g_ids.index(eos)] if (eos is not None and eos in g_ids) else g_ids
            raw_text = tokenizer.tokenizer.decode(eff_ids, skip_special_tokens=False)
            scored = score_prediction(name, raw_text, g_ids, gold_text, gold_ids, eos)
            recs[index] = {
                "i": index,
                "src": src_idx,
                "p_len": len(prompt_ids),
                "g_tok": len(gold_ids),
                **scored,
                "raw": raw_text,
            }

    timing = {
        "prefill_s": round(pf_s_tot, 4),
        "decode_s": round(dec_s_tot, 4),
        "total_s": round(pf_s_tot + dec_s_tot, 4),
        "prompt_tokens": prompt_toks_tot,
        "gen_tokens": gen_toks_tot,
    }
    return recs, timing


def _check_args(args) -> None:
    if args.variant not in ("plain", "stdres"):
        raise SystemExit(
            f"alf.eval.gen supports standard-residual variants (--variant plain / stdres), got --variant {args.variant!r}"
        )
    if (args.feedback_replaces_input, args.feedback_source) != ("residual", "outputs"):
        raise SystemExit(
            "alf.eval.gen does not support --feedback-replaces-input input or --feedback-source top ablations"
        )


def run_shard(args) -> None:
    import jax
    import jmp
    from jax.sharding import AxisType, Mesh, set_mesh

    from alf import model as am
    from alf import rungs as mid_rung
    from alf.marin.compat import register_gpu_kinds_for_pallas
    from alf.marin.recipe import model_config
    import experiments.grug.moe_hero_ep.model as gm
    from experiments.grug.moe_hero_ep.hero_recipe import HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE
    from experiments.grug.moe_hero_ep.train import MasterParamMode
    from levanter.checkpoint import load_checkpoint
    from levanter.tokenizers import load_tokenizer

    _check_args(args)
    mid_rung.register_mid_shapes()
    register_gpu_kinds_for_pallas()
    suite, manifest, records = load_bundle(args.bundle)
    step = resolve_step(args)
    hf_tok = load_tokenizer(os.environ.get("MARIN_TOKENIZER_DIR", "marin-community/marin-tokenizer"))
    tokenizer = MarinBatchTokenizer(hf_tok)
    bos = tokenizer.get_bos_token_id()
    eos = int(hf_tok.eos_token_id) if hf_tok.eos_token_id is not None else None

    cfg = model_config(shape=args.shape)
    max_seq_len = min(int(cfg.max_seq_len), PROMPT_BUCKETS[-1])
    mesh = Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1, 1, 1, 1),
        ("replica_dcn", "data", "context", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )
    mp = jmp.get_policy(HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE[MasterParamMode.DEVICE])
    out = Path(args.out)
    sdir = out / f"shard_{args.shard}"
    sdir.mkdir(parents=True, exist_ok=True)

    fbt_input_norm = am.run_fbt_input_norm(args.run_dir, args.feedback_share if args.variant == "stdres" else "none")
    t0 = time.time()
    with set_mesh(mesh):
        key = jax.random.key(0)
        base = gm.Transformer.init(cfg, key=key)
        if args.variant == "plain":
            model = base
        else:
            model = am.StdResTransformer.from_base(
                base,
                key=key,
                share=args.feedback_share,
                query=args.feedback_query,
                proj=args.feedback_proj,
                proj_rank=args.feedback_proj_rank,
                passes=2,
                eval_passes=2,
                jitter=0.0,
                bos_id=bos,
                fbt_input_norm=fbt_input_norm,
                depth=args.feedback_depth,
                embed_inject=am.read_embed_inject(args.run_dir),
            )

        ckpt = f"{args.run_dir}/checkpoints/step-{step}"
        model = load_checkpoint({"params": model}, ckpt, axis_mapping=None, mesh=mesh, allow_partial=False)["params"]
        model = mp.cast_to_compute(model)
        print(
            f"[gen] shard {args.shard}/{args.num_shards}: loaded {ckpt} variant={args.variant} mode={args.mode} "
            f"depth={args.feedback_depth} batch={args.batch_size} max_new={args.max_new_tokens} ({time.time() - t0:.1f}s)",
            flush=True,
        )

        run_prefill, run_decode, generate_batch = build_engine(model, cfg, args.mode, bos)

        selftest_res = None
        if args.selftest and args.shard == 0:
            selftest_res = run_selftest(model, args.variant, args.mode, bos, run_prefill, run_decode)
            if args.selftest_only:
                json.dump(selftest_res, open(out / "selftest.json", "w"), indent=1)
                return

        timing_micro = None
        if args.bench_timing and args.shard == 0:
            timing_micro = run_timing_bench(bos, run_prefill, run_decode, args.variant, args.mode)

        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks.strip() else list(TASKS_13)
        suite_by_name = {t["name"]: t for t in suite["tasks"]}
        done_tasks = []
        task_timings = {}

        for name in wanted:
            if name not in suite_by_name:
                raise SystemExit(f"unknown task {name!r}")
            final = sdir / f"{name}.jsonl"
            tfile = sdir / f"{name}.timing.json"
            if final.exists() and tfile.exists():
                done_tasks.append(name)
                task_timings[name] = json.load(open(tfile))
                continue
            task = suite_by_name[name]
            delimiter = manifest["tasks"][name]["continuation_delimiter"]
            indexed = task_pool(records[name], args.max_per_task)
            recs, tstats = eval_task_shard(
                task,
                indexed,
                delimiter,
                tokenizer=tokenizer,
                bos=bos,
                eos=eos,
                max_seq_len=max_seq_len,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                generate_batch=generate_batch,
                shard=args.shard,
                num_shards=args.num_shards,
            )
            tmp = sdir / f"{name}.jsonl.tmp"
            with tmp.open("w") as stream:
                for index in sorted(recs):
                    stream.write(json.dumps(recs[index], ensure_ascii=False) + "\n")
            os.replace(tmp, final)
            json.dump(tstats, open(tfile, "w"), indent=1)
            done_tasks.append(name)
            task_timings[name] = tstats

            n = len(recs)
            em_p = sum(r["em_primary"] for r in recs.values()) / max(n, 1)
            em_n = sum(r["em_norm"] for r in recs.values()) / max(n, 1)
            f1_m = sum(r["f1"] for r in recs.values()) / max(n, 1)
            tok_m = sum(r["tok_prefix"] for r in recs.values()) / max(n, 1)
            print(
                f"[gen] shard {args.shard} task={name:20s} n={n:4d} em={em_p*100:5.2f}% (norm={em_n*100:5.2f}%) "
                f"f1={f1_m*100:5.2f}% tok_pfx={tok_m*100:5.2f}% "
                f"pf={tstats['prefill_s']:.1f}s dec={tstats['decode_s']:.1f}s ({time.time() - t0:.0f}s)",
                flush=True,
            )

    report = {
        "run_dir": args.run_dir,
        "step": step,
        "variant": args.variant,
        "mode": args.mode,
        "feedback_share": args.feedback_share,
        "feedback_query": args.feedback_query,
        "feedback_depth": args.feedback_depth,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "max_per_task": args.max_per_task,
        "shard": args.shard,
        "num_shards": args.num_shards,
        "tasks": done_tasks,
        "task_timings": task_timings,
        "timing_micro": timing_micro,
        "selftest": selftest_res,
        "seconds": round(time.time() - t0, 2),
    }
    tmp = out / f"shard_{args.shard}.json.tmp"
    json.dump(report, open(tmp, "w"), indent=1)
    os.replace(tmp, out / f"shard_{args.shard}.json")


def merge(args) -> None:
    step = resolve_step(args)
    out = Path(args.out)
    shards = [json.load(open(out / f"shard_{i}.json")) for i in range(args.num_shards)]
    wanted = shards[0]["tasks"]
    tasks_out = {}

    tot_pf_s, tot_dec_s, tot_p_toks, tot_g_toks = 0.0, 0.0, 0, 0
    for name in wanted:
        rows = []
        for i in range(args.num_shards):
            with open(out / f"shard_{i}" / f"{name}.jsonl") as stream:
                rows.extend(json.loads(line) for line in stream if line.strip())
        idx = sorted(r["i"] for r in rows)
        if idx != list(range(len(idx))):
            raise SystemExit(f"{name}: incomplete shard cover ({len(idx)} rows)")
        n = len(rows)
        pf_s = max(s["task_timings"][name]["prefill_s"] for s in shards)
        dec_s = max(s["task_timings"][name]["decode_s"] for s in shards)
        p_toks = sum(s["task_timings"][name]["prompt_tokens"] for s in shards)
        g_toks = sum(s["task_timings"][name]["gen_tokens"] for s in shards)
        tot_pf_s += pf_s
        tot_dec_s += dec_s
        tot_p_toks += p_toks
        tot_g_toks += g_toks
        tasks_out[name] = {
            "domain": TASK_DOMAIN.get(name, "other"),
            "n": n,
            "em_primary": sum(r["em_primary"] for r in rows) / n,
            "em_norm": sum(r["em_norm"] for r in rows) / n,
            "f1": sum(r["f1"] for r in rows) / n,
            "em_strict": sum(r["em_strict"] for r in rows) / n,
            "tok_prefix": sum(r["tok_prefix"] for r in rows) / n,
            "avg_gen_len": sum(r["gen_len"] for r in rows) / n,
            "prefill_s": round(pf_s, 3),
            "decode_s": round(dec_s, 3),
            "prompt_tokens": p_toks,
            "gen_tokens": g_toks,
        }

    # Domain-balanced averages across the three completion domains (Knowledge, Reading Comprehension, Mathematics)
    domains = {}
    for dom in ("knowledge", "reading_comprehension", "mathematics"):
        names = [t for t in wanted if TASK_DOMAIN.get(t) == dom]
        if not names:
            continue
        domains[dom] = {
            "tasks": names,
            "em_primary": sum(tasks_out[t]["em_primary"] for t in names) / len(names),
            "em_norm": sum(tasks_out[t]["em_norm"] for t in names) / len(names),
            "f1": sum(tasks_out[t]["f1"] for t in names) / len(names),
            "em_strict": sum(tasks_out[t]["em_strict"] for t in names) / len(names),
            "tok_prefix": sum(tasks_out[t]["tok_prefix"] for t in names) / len(names),
        }

    macro_13 = {
        m: sum(tasks_out[t][m] for t in wanted) / len(wanted)
        for m in ("em_primary", "em_norm", "f1", "em_strict", "tok_prefix")
    }
    domain_avg = (
        {
            m: sum(domains[d][m] for d in domains) / len(domains)
            for m in ("em_primary", "em_norm", "f1", "em_strict", "tok_prefix")
        }
        if domains
        else {}
    )

    report = {
        "run_dir": args.run_dir,
        "step": step,
        "variant": shards[0]["variant"],
        "mode": shards[0]["mode"],
        "feedback_share": shards[0]["feedback_share"],
        "feedback_query": shards[0]["feedback_query"],
        "feedback_depth": shards[0]["feedback_depth"],
        "batch_size": shards[0]["batch_size"],
        "max_new_tokens": shards[0]["max_new_tokens"],
        "max_per_task": shards[0]["max_per_task"],
        "num_shards": args.num_shards,
        "tasks": tasks_out,
        "domains": domains,
        "task_macro": macro_13,
        "domain_balanced": domain_avg,
        "overhead": {
            "wall_seconds": max(s["seconds"] for s in shards),
            "sum_prefill_s": round(tot_pf_s, 3),
            "sum_decode_s": round(tot_dec_s, 3),
            "sum_compute_s": round(tot_pf_s + tot_dec_s, 3),
            "prompt_tokens": tot_p_toks,
            "gen_tokens": tot_g_toks,
            "micro": shards[0].get("timing_micro"),
        },
        "selftest": shards[0].get("selftest"),
    }
    json.dump(report, open(out / "gen.json", "w"), indent=1)
    json.dump(
        {
            "mode": report["mode"],
            "task_macro": macro_13,
            "domain_balanced": domain_avg,
            "wall_seconds": report["overhead"]["wall_seconds"],
            "sum_prefill_s": report["overhead"]["sum_prefill_s"],
            "sum_decode_s": report["overhead"]["sum_decode_s"],
        },
        open(out / "done.json", "w"),
        indent=1,
    )
    print(
        f"[gen merge {report['mode']}] 13-task macro: em_primary={macro_13['em_primary']*100:.2f}% "
        f"f1={macro_13['f1']*100:.2f}% tok_pfx={macro_13['tok_prefix']*100:.2f}% | "
        f"domain-avg: em_primary={domain_avg.get('em_primary', 0)*100:.2f}% "
        f"f1={domain_avg.get('f1', 0)*100:.2f}% | "
        f"pf={tot_pf_s:.1f}s dec={tot_dec_s:.1f}s wall={report['overhead']['wall_seconds']:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--variant", choices=("plain", "stdres"), default="stdres")
    ap.add_argument("--feedback-share", choices=("pool", "fbt"), default="pool")
    ap.add_argument("--feedback-query", choices=("shared", "own", "uniform"), default="shared")
    ap.add_argument("--feedback-proj", choices=("none", "slot"), default="none")
    ap.add_argument("--feedback-proj-rank", type=int, default=0)
    ap.add_argument("--feedback-depth", default="whole")
    ap.add_argument("--feedback-replaces-input", default="residual")
    ap.add_argument("--feedback-source", default="outputs")
    ap.add_argument("--mode", choices=("soft", "soft1", "fused2"), default="fused2")
    ap.add_argument("--shape", default="d1024", choices=("d768", "d896", "d1024"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-per-task", type=int, default=-1)
    ap.add_argument("--tasks", default="", help="comma-separated task names (default: the 13 completion tasks of Table 4)")
    ap.add_argument("--bundle", default=BUNDLE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-only", action="store_true")
    ap.add_argument("--bench-timing", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
