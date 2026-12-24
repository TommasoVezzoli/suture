**Predictors vs incremental recovery** — one common target.

| ratio | R²_y* vs incremental recovery | R²_y vs incremental recovery | R²_x vs incremental recovery | effective rank vs incremental recovery | layer depth vs incremental recovery | producers below the damage floor |
|---|---|---|---|---|---|---|
| 0.125 | +0.557 | +0.557 | +0.588 | -0.133 | +0.479 | 22 cut-only, 31 mean-shift, of 70 |
| 0.25 | +0.594 | +0.594 | +0.580 | -0.234 | +0.450 | 10 cut-only, 12 mean-shift, of 70 |
| 0.375 | +0.652 | +0.652 | +0.600 | -0.096 | +0.416 | 6 cut-only, 6 mean-shift, of 70 |
| 0.5 | +0.571 | +0.571 | +0.539 | +0.060 | +0.252 | 6 cut-only, 6 mean-shift, of 70 |
| 0.625 | +0.433 | +0.433 | +0.358 | +0.216 | +0.011 | 6 cut-only, 6 mean-shift, of 70 |
| 0.75 | +0.326 | +0.326 | +0.266 | +0.258 | -0.190 | 6 cut-only, 6 mean-shift, of 70 |
| 0.875 | +0.156 | +0.156 | +0.145 | +0.463 | -0.398 | 6 cut-only, 6 mean-shift, of 70 |

**Diagnostic — predictors vs repaired damage** (a different target; not comparable with the table above).

| ratio | R²_y* vs repaired damage | R²_y vs repaired damage | R²_x vs repaired damage | effective rank vs repaired damage | layer depth vs repaired damage | producers below the damage floor |
|---|---|---|---|---|---|---|
| 0.125 | -0.122 | -0.123 | -0.085 | +0.071 | -0.131 | 22 cut-only, 31 mean-shift, of 70 |
| 0.25 | +0.102 | +0.103 | +0.123 | +0.050 | -0.013 | 10 cut-only, 12 mean-shift, of 70 |
| 0.375 | +0.052 | +0.052 | +0.142 | +0.018 | +0.002 | 6 cut-only, 6 mean-shift, of 70 |
| 0.5 | +0.104 | +0.104 | +0.186 | -0.042 | +0.037 | 6 cut-only, 6 mean-shift, of 70 |
| 0.625 | +0.157 | +0.157 | +0.225 | -0.086 | +0.108 | 6 cut-only, 6 mean-shift, of 70 |
| 0.75 | +0.123 | +0.123 | +0.205 | -0.063 | +0.077 | 6 cut-only, 6 mean-shift, of 70 |
| 0.875 | +0.074 | +0.074 | +0.131 | -0.100 | +0.051 | 6 cut-only, 6 mean-shift, of 70 |

**Retained producers** — mean-shift damage at least 0.5 pp, so the incremental target's denominator is above the floor; the gain is mean-shift damage minus solve damage, in pp. No coefficient below 5 retained producers. Depth is a descriptive check for confounding, not a control.

| ratio | producers retained | R²_y* vs incremental recovery | R²_y* vs gain (pp) | depth vs incremental recovery | depth vs gain (pp) | R²_y* vs depth | R²_y* vs incremental recovery, depth held fixed | R²_y* vs gain, depth held fixed |
|---|---|---|---|---|---|---|---|---|
| 0.125 | 39 of 70 | +0.803 | +0.737 | +0.680 | +0.673 | +0.753 | +0.603 | +0.472 |
| 0.25 | 58 of 70 | +0.706 | +0.616 | +0.504 | +0.425 | +0.653 | +0.576 | +0.494 |
| 0.375 | 64 of 70 | +0.772 | +0.631 | +0.430 | +0.362 | +0.636 | +0.715 | +0.557 |
| 0.5 | 64 of 70 | +0.732 | +0.620 | +0.359 | +0.366 | +0.600 | +0.691 | +0.538 |
| 0.625 | 64 of 70 | +0.610 | +0.567 | +0.124 | +0.283 | +0.589 | +0.669 | +0.516 |
| 0.75 | 64 of 70 | +0.447 | +0.509 | -0.115 | +0.136 | +0.590 | +0.642 | +0.535 |
| 0.875 | 64 of 70 | +0.244 | +0.271 | -0.300 | -0.064 | +0.630 | +0.584 | +0.401 |

Within each section holding at least 5 retained producers (`layer_profile.classify_section`):

| ratio | section | producers retained | R²_y* vs incremental recovery | R²_y* vs gain (pp) |
|---|---|---|---|---|
| 0.125 | backbone | 14 | +0.503 | +0.310 |
| 0.125 | head | 9 | +0.700 | +0.683 |
| 0.125 | neck | 16 | +0.729 | +0.838 |
| 0.25 | backbone | 23 | +0.295 | +0.282 |
| 0.25 | head | 11 | +0.764 | +0.582 |
| 0.25 | neck | 24 | +0.770 | +0.718 |
| 0.375 | backbone | 25 | +0.731 | +0.420 |
| 0.375 | head | 13 | +0.121 | +0.703 |
| 0.375 | neck | 26 | +0.625 | +0.652 |
| 0.5 | backbone | 25 | +0.755 | +0.408 |
| 0.5 | head | 13 | -0.154 | +0.736 |
| 0.5 | neck | 26 | +0.676 | +0.647 |
| 0.625 | backbone | 25 | +0.747 | +0.367 |
| 0.625 | head | 13 | -0.027 | +0.533 |
| 0.625 | neck | 26 | +0.663 | +0.677 |
| 0.75 | backbone | 25 | +0.837 | +0.498 |
| 0.75 | head | 13 | +0.044 | +0.516 |
| 0.75 | neck | 26 | +0.562 | +0.614 |
| 0.875 | backbone | 25 | +0.915 | +0.607 |
| 0.875 | head | 13 | +0.275 | +0.467 |
| 0.875 | neck | 26 | +0.471 | +0.388 |
