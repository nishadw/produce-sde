# Filter adjoint: results

Plan: [plan.md](plan.md). Table: [`tables/gradient_cost.json`](tables/gradient_cost.json).

## Verdict
| Criterion | Result |
|---|---|
| 1. Autodiff gradient = backward Kolmogorov message | **Met** (`test_reverse_mode_gradient_is_the_backward_kolmogorov_message`, spoiled and right-censored fruit; `log L = log(g_0 . p_0)` to 1e-4) |
| 2. Flat gradient memory | **Met**: 13.9 MB at every span from 8 to 256 days (`test_gradient_memory_does_not_grow_with_elapsed_time`: 16x span, same bytes) |

## Gradient cost (CPU, 16 fruit x 6 photos)

| Span (days) | Grid filter memory | Grid filter time | Latent SDE memory | Latent SDE time |
|---|---|---|---|---|
| 8 | 13.9 MB | 0.011 s | 262 MB | 0.19 s |
| 32 | 13.9 MB | 0.011 s | 262 MB | 0.29 s |
| 128 | 13.9 MB | 0.010 s | 263 MB | 0.55 s |
| 256 | 13.9 MB | 0.011 s | 263 MB | 0.94 s |

## What it says
1. Reverse-mode AD through the forward Fokker-Planck filter computes exactly the backward Kolmogorov messages (the
   continuous-state analogue of "forward-backward is backprop"). No custom adjoint is needed: JAX already performs the
   backward solve, and the identity is now a regression test.
2. The cost of a gradient does not depend on how long a fruit is watched, because elapsed time enters only as which of
   13 precomputed propagator powers are applied. The latent SDE's time grows with the span (5x from 8 to 256 days);
   its memory is also nearly flat because Diffrax checkpoints, so the gap is 19x in memory and 17-85x in time.
3. Novelty is modest: the identity is the known forward-backward/backprop correspondence carried to a killed
   diffusion on a grid. Its value for the paper is the cost result and the test that pins it.
