**Predictors vs incremental recovery** — one common target.

| ratio | R²_y* vs incremental recovery | R²_y vs incremental recovery | R²_x vs incremental recovery | effective rank vs incremental recovery | layer depth vs incremental recovery | producers below the damage floor |
|---|---|---|---|---|---|---|
| 0.125 | +0.260 | +0.231 | +0.219 | -0.143 | -0.078 | 33 cut-only, 34 mean-shift, of 37 |
| 0.25 | +0.121 | +0.121 | +0.128 | -0.034 | -0.267 | 18 cut-only, 21 mean-shift, of 37 |
| 0.375 | +0.557 | +0.557 | +0.539 | -0.462 | +0.006 | 11 cut-only, 15 mean-shift, of 37 |
| 0.5 | +0.787 | +0.787 | +0.845 | -0.738 | +0.105 | 7 cut-only, 7 mean-shift, of 37 |
| 0.625 | +0.690 | +0.690 | +0.759 | -0.755 | +0.250 | 6 cut-only, 5 mean-shift, of 37 |
| 0.75 | +0.695 | +0.695 | +0.745 | -0.685 | +0.154 | 4 cut-only, 3 mean-shift, of 37 |
| 0.875 | +0.700 | +0.700 | +0.741 | -0.563 | +0.268 | 1 cut-only, 3 mean-shift, of 37 |

**Diagnostic — predictors vs repaired damage** (a different target; not comparable with the table above).

| ratio | R²_y* vs repaired damage | R²_y vs repaired damage | R²_x vs repaired damage | effective rank vs repaired damage | layer depth vs repaired damage | producers below the damage floor |
|---|---|---|---|---|---|---|
| 0.125 | -0.336 | -0.315 | -0.305 | +0.319 | -0.069 | 33 cut-only, 34 mean-shift, of 37 |
| 0.25 | -0.585 | -0.585 | -0.563 | +0.398 | -0.109 | 18 cut-only, 21 mean-shift, of 37 |
| 0.375 | -0.528 | -0.528 | -0.542 | +0.656 | -0.132 | 11 cut-only, 15 mean-shift, of 37 |
| 0.5 | -0.745 | -0.745 | -0.772 | +0.705 | -0.240 | 7 cut-only, 7 mean-shift, of 37 |
| 0.625 | -0.714 | -0.714 | -0.743 | +0.762 | -0.253 | 6 cut-only, 5 mean-shift, of 37 |
| 0.75 | -0.670 | -0.670 | -0.694 | +0.655 | -0.175 | 4 cut-only, 3 mean-shift, of 37 |
| 0.875 | -0.560 | -0.560 | -0.565 | +0.458 | -0.058 | 1 cut-only, 3 mean-shift, of 37 |

**Retained producers** — mean-shift damage at least 0.5 pp, so the incremental target's denominator is above the floor; the gain is mean-shift damage minus solve damage, in pp. No coefficient below 5 retained producers. Depth is a descriptive check for confounding, not a control.

| ratio | producers retained | R²_y* vs incremental recovery | R²_y* vs gain (pp) | depth vs incremental recovery | depth vs gain (pp) | R²_y* vs depth | R²_y* vs incremental recovery, depth held fixed | R²_y* vs gain, depth held fixed |
|---|---|---|---|---|---|---|---|---|
| 0.125 | 3 of 37 | — | — | — | — | — | — | — |
| 0.25 | 16 of 37 | +0.309 | +0.218 | -0.209 | -0.100 | +0.141 | +0.349 | +0.235 |
| 0.375 | 22 of 37 | +0.703 | +0.479 | +0.158 | +0.025 | +0.378 | +0.704 | +0.508 |
| 0.5 | 30 of 37 | +0.900 | +0.354 | +0.183 | -0.166 | +0.345 | +0.907 | +0.444 |
| 0.625 | 32 of 37 | +0.728 | +0.349 | +0.327 | +0.066 | +0.390 | +0.690 | +0.352 |
| 0.75 | 34 of 37 | +0.706 | +0.235 | +0.183 | -0.085 | +0.433 | +0.708 | +0.303 |
| 0.875 | 34 of 37 | +0.655 | +0.313 | +0.212 | +0.073 | +0.475 | +0.644 | +0.317 |

Within each section holding at least 5 retained producers (`layer_profile.classify_section`):

| ratio | section | producers retained | R²_y* vs incremental recovery | R²_y* vs gain (pp) |
|---|---|---|---|---|
| 0.25 | backbone | 13 | +0.225 | -0.049 |
| 0.375 | backbone | 16 | +0.603 | +0.638 |
| 0.5 | backbone | 21 | +0.887 | +0.549 |
| 0.5 | transformer | 6 | +0.657 | +0.429 |
| 0.625 | backbone | 22 | +0.621 | +0.370 |
| 0.625 | transformer | 6 | +0.943 | +0.771 |
| 0.75 | backbone | 23 | +0.682 | +0.459 |
| 0.75 | transformer | 7 | +0.536 | +0.214 |
| 0.875 | backbone | 23 | +0.504 | +0.367 |
| 0.875 | transformer | 7 | +0.750 | +0.071 |
