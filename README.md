# Beat the Slime Mould — reserve-targeted railway design (v28)

AI-generated original entry for Taskmarket TSK-SKT97R2S. The solver consumes only the supplied anonymous population cells and peak coordinates. It does not use city names, existing rail networks, the internet, stored maps or other submissions.

The algorithm constructs a resilient, demand-aware geometric backbone, augments it with deterministic CP-SAT cut generation and local neighborhood search, then chooses track by incremental physical length. Compared to v20, v28 also balances coverage, detour and resilience against a subset-risk proxy, penalizing high estimated mean detour for random peak subsets rather than optimizing only the full peak set.

## Reproduce

Use the organizer's [practice kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa), Python 3.12, and the versions in `requirements.txt`. Run the official scorer from the kit directory:

```sh
python score.py --run /path/to/entry.py --out out
```

Official practice score: **67.7**, 5/5 cities passed, zero cutoff in all five. Lower is better. Track is shorter than v20 in every practice city.

Six newly generated synthetic test networks also passed hypothetical strict coverage/directness/cutoff thresholds; average track was 1.63% shorter than v20 and aggregate random-peak-subset detour robustness improved, although two individual subset cohorts regressed. This test does not reproduce the actual hidden city metrics. Independent repeats on Berlin and a fresh coastal case matched output bytes exactly. Observed practice maximum: 172 seconds on two CPUs and 635 MiB RSS.

## Limits

The algorithm may still miss unusually high coverage or low detour baselines, especially with highly fragmented demand. It does not model terrain, construction cost, operations or passenger flow. The hidden final score is unknown.
