# MTP under TP>1 — design record

MTP works under TP>1 on `turbo-onto-main` (`f211acf` broadcast of rank-0 draft ids +
verify outcome; `8efe2f8` sharding of the draft's dense and expert weights). This note
records why the apparent further optimization — "run the draft on rank 0 only" — is
unsound, so it is not retried.

## Why the draft forward must run on every rank

1. **The draft forward is sharded compute, not redundant work.** `Qwen4ExpMTPDraft.load`
   cuts the draft's dense weights and expert pieces per rank when `tp.size > 1`
   (`models/qwen4_exp/mtp.py`, commit `8efe2f8`), and the draft embeds the target's
   `Qwen4ExpDecoderLayer` (`mtp.py` ~:177) built from TP-sharded linears and GDN
   (`layers/linear.py`, `layers/linear_attn/gdn.py`). Each rank computes its shard; the
   allreduces combine the partial outputs.

2. **Skipping the draft on ranks > 0 deadlocks rank 0.** Those layers issue blocking TP
   collectives in forward — `ParallelGroup.all_reduce/all_gather`
   (`distributed/plan.py`) → pynccl/NCCL or `torch.distributed`, requiring every TP
   rank to participate. If ranks > 0 never enter the draft forward, rank 0 blocks
   forever on the first collective inside it. The gloo `tp_cpu_group` broadcast added in
   `f211acf` is control-plane only; it cannot stand in for the data-plane TP collectives
   the draft forward itself needs.

3. **The id broadcast already exists.** `f211acf` broadcasts rank 0's drafted ids
   (`spec/runner.py`, `_draft_host` → `broadcast(buf, src=0)`) and the verify outcome.
   TP=1 is already collective-free. Rank 0 is already the sole authority on *sampling*;
   the sharded draft math is the only thing ranks > 0 still do, and they must.

## The sound-but-expensive alternative (not recommended)

A rank-0-only draft is a redesign, not a patch:
- gather full draft weights onto rank 0 at load (2× draft memory incl. the resident
  expert bank, plus a load-time collective),
- run the draft under a size-1 `ParallelGroup` override,
- handle ranks > 0 no longer writing the chain KV that `post_verify`'s extend forward
  reads as prefix (stale-state hazard).

Even then, one rank doing the full draft alone is ~2× the draft compute of today's
halved-per-rank sharded work — a latency win only if the chain is allreduce-latency
bound, a loss otherwise.

## Test-coverage caveat

`tests/spec` has no TP>1 coverage (no `tp_info`/`ParallelGroup` references), so any
speculative-path change validates only against a real TP2 launch; a green
`pytest tests/spec` proves nothing about cross-rank behaviour.
