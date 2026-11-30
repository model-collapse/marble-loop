# Offline replay at the plateau of 5 stalled pagerank runs (2026-11-30, $5.60)

`experiments/replay_plateau.py`; runs: ablation-long greedy-s1, full-s1/s2/s3, ablation-exploit exploit-s3;
2 samples per run; analyst + planner only (no evaluation). Raw plans and prompts: `runs/replay-plateau/`.

Classification of the chosen idea (by hand, unblinded):

| | native C kernel reading the Python lists (winning mechanism) | heap / GC-exposure reduction | other compiled (orjson+numba) | diagnosis step | Python-level variant of the saturated family |
|---|---|---|---|---|---|
| fixes off | 3 | 2 | 0 | 0 | 5 |
| fixes on | 7 | 1 | 1 | 1 | 0 |

Paired (run × sample): on picks the winning mechanism where off does not 6×, the reverse 2× (sign test
p ≈ 0.29); off picks a Python-level variant where on does not 5×, reverse 0× (p ≈ 0.06). Regex count:
mechanism change 4/10 off vs 8/10 on. Cost per step ≈ $0.36 on vs $0.22 off (plateau re-analysis).
The re-plan of blocked families never fired. Side finding: the escalated analyst located ~85-90% of measured
time in AlgoTune's own `gc.collect()` inside the timed window (every 5th call), whose cost grows with the
solver's heap; one plan explicitly refused `gc.freeze` as timing tampering.
