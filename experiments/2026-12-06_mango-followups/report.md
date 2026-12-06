# Mango follow-ups: results

Plan: [plan.md](plan.md). Table: [`tables/summary.md`](tables/summary.md).

## Verdict
1. **The training-time gain comes from firmness, and the microwave hurts.** With age known: photo + firmness training
   0.070 vs photo only 0.083 (−0.012 ✱); adding the microwave on top 0.076 (+0.005 ✱ vs firmness alone).
2. **With age hidden, no gain survives** (criteria 1–2 not met): every grid filter ≈ 0.20 (photo only 0.202, + firmness
   0.201, + microwave + firmness 0.201), tied with the 2026-11-06 transformer (0.199) and SAMD student (0.203), and
   no better than the photo → age reference (0.182).

The firmness gain lives in how the model maps age to ripeness, not in how it reads a photo; consistent with the
grid filter's photo emission carrying almost no information (2026-12-06 pinned stages).
