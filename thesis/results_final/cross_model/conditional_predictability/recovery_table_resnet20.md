**Predictors vs incremental recovery** — one common target.

| ratio | R²_y* vs incremental recovery | R²_y vs incremental recovery | R²_x vs incremental recovery | effective rank vs incremental recovery | layer depth vs incremental recovery | producers below the damage floor |
|---|---|---|---|---|---|---|
| 0.125 | +0.254 | +0.254 | +0.288 | -0.237 | -0.288 | 6 cut-only, 9 mean-shift, of 9 |
| 0.25 | +0.700 | +0.700 | +0.933 | -0.533 | -0.667 | 4 cut-only, 6 mean-shift, of 9 |
| 0.375 | +0.917 | +0.917 | +0.950 | -0.533 | -0.600 | 0 cut-only, 5 mean-shift, of 9 |
| 0.5 | +0.867 | +0.867 | +0.867 | -0.467 | -0.550 | 0 cut-only, 1 mean-shift, of 9 |
| 0.625 | +0.783 | +0.783 | +0.800 | -0.400 | -0.433 | 0 cut-only, 0 mean-shift, of 9 |
| 0.75 | +0.850 | +0.850 | +0.817 | -0.583 | -0.667 | 0 cut-only, 0 mean-shift, of 9 |
| 0.875 | +0.783 | +0.783 | +0.700 | -0.600 | -0.750 | 0 cut-only, 0 mean-shift, of 9 |

**Diagnostic — predictors vs repaired damage** (a different target; not comparable with the table above).

| ratio | R²_y* vs repaired damage | R²_y vs repaired damage | R²_x vs repaired damage | effective rank vs repaired damage | layer depth vs repaired damage | producers below the damage floor |
|---|---|---|---|---|---|---|
| 0.125 | -0.111 | -0.111 | -0.171 | +0.616 | +0.616 | 6 cut-only, 9 mean-shift, of 9 |
| 0.25 | -0.288 | -0.288 | -0.610 | +0.763 | +0.814 | 4 cut-only, 6 mean-shift, of 9 |
| 0.375 | -0.412 | -0.412 | -0.563 | +0.975 | +0.958 | 0 cut-only, 5 mean-shift, of 9 |
| 0.5 | -0.383 | -0.383 | -0.383 | +0.983 | +0.983 | 0 cut-only, 1 mean-shift, of 9 |
| 0.625 | +0.133 | +0.133 | +0.033 | +0.850 | +0.850 | 0 cut-only, 0 mean-shift, of 9 |
| 0.75 | +0.100 | +0.100 | +0.167 | +0.867 | +0.800 | 0 cut-only, 0 mean-shift, of 9 |
| 0.875 | +0.250 | +0.250 | +0.367 | +0.550 | +0.633 | 0 cut-only, 0 mean-shift, of 9 |

**Retained producers** — mean-shift damage at least 0.5 pp, so the incremental target's denominator is above the floor; the gain is mean-shift damage minus solve damage, in pp. No coefficient below 5 retained producers. Depth is a descriptive check for confounding, not a control.

| ratio | producers retained | R²_y* vs incremental recovery | R²_y* vs gain (pp) | depth vs incremental recovery | depth vs gain (pp) | R²_y* vs depth | R²_y* vs incremental recovery, depth held fixed | R²_y* vs gain, depth held fixed |
|---|---|---|---|---|---|---|---|---|
| 0.125 | 0 of 9 | — | — | — | — | — | — | — |
| 0.25 | 3 of 9 | — | — | — | — | — | — | — |
| 0.375 | 4 of 9 | — | — | — | — | — | — | — |
| 0.5 | 8 of 9 | +0.881 | +0.786 | -0.643 | +0.214 | -0.333 | +0.923 | +0.931 |
| 0.625 | 9 of 9 | +0.783 | +0.533 | -0.433 | +0.517 | -0.250 | +0.774 | +0.799 |
| 0.75 | 9 of 9 | +0.850 | +0.750 | -0.667 | +0.167 | -0.367 | +0.873 | +0.884 |
| 0.875 | 9 of 9 | +0.783 | +0.767 | -0.750 | -0.017 | -0.333 | +0.855 | +0.807 |
