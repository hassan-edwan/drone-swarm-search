# Lawnmower sweep on the 300-mission comparison conditions

`python scripts/paired_eval.py --methods sweep --conditions <c> --episodes 300 --workers 2`, seeds 0-299,
the same mission seeds as the rule / tuned-policy comparison in docs/PHASE4.md. Share found:

| Condition | Sweep |
|---|---|
| wild_mix | 14.0% |
| urban_mix | 62.5% |
| flood_mix_heldout | 44.9% |
| wild_real_catoctin | 7.9% |
| wild_real_hamlet | 23.1% |
