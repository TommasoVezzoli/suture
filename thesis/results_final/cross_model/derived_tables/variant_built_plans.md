# Plans built for the other variants

DERIVED by `scripts/variant_built_plans.py`; regenerate, never edit. One calibration draw (the protocol's). Compression and parameters are the solve row's. Recovered: the share of no repair's loss the solve recovers.

## ResNet-20

Dense: 0.9184 (top-1 accuracy), 272,474 parameters.

- **Built for none**: overlap with the solve-built plans 7.569 to 21.300 % of parameters; recovered_pct in the overlap 67.5 to 83.7 % (4 of 9 plans), against 88.0 to 94.4 % on the solve's own plans (4 of 10); the solve is above none at 9 of 9 plans built for it, by 1 pp or more at 5.
- **Built for mean shift**: overlap with the solve-built plans 7.569 to 25.520 % of parameters; solve_minus_pp in the overlap 1.00 to 5.39 pp (5 of 8 plans), against 3.27 to 25.67 pp on the solve's own plans (5 of 10); the solve is above mean shift at 8 of 8 plans built for it, by 1 pp or more at 5.

### Built for the solve

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.05` | 0.5 | 251,850 | 7.569 % | 0.825100 | 0.874500 | 0.907200 | 8.21 | 3.27 | 88.0 % |
| `budget_0.15` | 1 | 240,346 | 11.791 % | 0.741700 | 0.856500 | 0.907700 | 16.60 | 5.12 | 93.9 % |
| `budget_0.3` | 1.5, 2 | 226,022 | 17.048 % | 0.660800 | 0.831800 | 0.900500 | 23.97 | 6.87 | 93.1 % |
| `budget_0.5` | 3 | 216,210 | 20.649 % | 0.439200 | 0.699000 | 0.891400 | 45.22 | 19.24 | 94.4 % |
| `budget_0.75` | 4 | 205,818 | 24.463 % | 0.440400 | 0.629900 | 0.886600 | 44.62 | 25.67 | 93.3 % |
| `budget_1.0` | 5 | 196,006 | 28.064 % | 0.367300 | 0.554500 | 0.878900 | 51.16 | 32.44 | 92.8 % |
| `budget_1.5` | 7.5 | 184,458 | 32.303 % | 0.268200 | 0.436900 | 0.863900 | 59.57 | 42.70 | 91.6 % |
| `budget_2.0` | 10 | 177,522 | 34.848 % | 0.230800 | 0.362700 | 0.848100 | 61.73 | 48.54 | 89.8 % |
| `budget_3.0` | 15 | 166,550 | 38.875 % | 0.169600 | 0.295300 | 0.825800 | 65.62 | 53.05 | 87.6 % |
| `budget_5.0` | 20 | 146,342 | 46.291 % | 0.131200 | 0.182700 | 0.777700 | 64.65 | 59.50 | 82.1 % |

### Built for none

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.1` | 0.25 | 269,630 | 1.044 % | 0.913300 | n/a | 0.916600 | 0.33 | n/a | 64.7 % |
| `budget_0.3` | 0.5 | 267,350 | 1.881 % | 0.910900 | n/a | 0.914400 | 0.35 | n/a | 46.7 % |
| `budget_0.5` | 1 | 260,462 | 4.408 % | 0.905400 | n/a | 0.913600 | 0.82 | n/a | 63.1 % |
| `budget_0.75` | 1.5 | 257,618 | 5.452 % | 0.900700 | n/a | 0.910100 | 0.94 | n/a | 53.1 % |
| `budget_1.0` | 2, 3, 4 | 255,306 | 6.301 % | 0.898000 | n/a | 0.910500 | 1.25 | n/a | 61.3 % |
| `budget_1.5` | 5 | 248,450 | 8.817 % | 0.869200 | n/a | 0.910400 | 4.12 | n/a | 83.7 % |
| `budget_3.0` | 7.5, 10 | 235,722 | 13.488 % | 0.864600 | n/a | 0.901000 | 3.64 | n/a | 67.7 % |
| `budget_5.0` | 15 | 224,798 | 17.497 % | 0.827900 | n/a | 0.889000 | 6.11 | n/a | 67.5 % |
| `budget_7.5` | 20 | 214,438 | 21.300 % | 0.780400 | n/a | 0.885700 | 10.53 | n/a | 76.3 % |

### Built for mean shift

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.15` | 0.25 | 260,462 | 4.408 % | n/a | 0.910800 | 0.916000 | n/a | 0.52 | n/a |
| `budget_0.2` | 0.5 | 258,746 | 5.038 % | n/a | 0.909600 | 0.913700 | n/a | 0.41 | n/a |
| `budget_0.3` | 1, 1.5 | 253,574 | 6.936 % | n/a | 0.905100 | 0.913500 | n/a | 0.84 | n/a |
| `budget_0.5` | 2 | 246,138 | 9.666 % | n/a | 0.896800 | 0.906800 | n/a | 1.00 | n/a |
| `budget_1.0` | 3, 4 | 232,266 | 14.757 % | n/a | 0.891700 | 0.906800 | n/a | 1.51 | n/a |
| `budget_1.5` | 5, 7.5 | 220,246 | 19.168 % | n/a | 0.873300 | 0.896600 | n/a | 2.33 | n/a |
| `budget_2.0` | 10 | 213,294 | 21.720 % | n/a | 0.854500 | 0.891800 | n/a | 3.73 | n/a |
| `budget_3.0` | 15, 20 | 202,938 | 25.520 % | n/a | 0.828600 | 0.882500 | n/a | 5.39 | n/a |

## YOLO-NAS-Pose-N

Dense: 0.60078 (OKS average precision), 6,856,107 parameters.

- **Built for none**: overlap with the solve-built plans 11.500 to 21.005 % of parameters; recovered_pct in the overlap 81.7 to 85.7 % (4 of 10 plans), against 97.2 to 100.0 % on the solve's own plans (5 of 11); the solve is above none at 10 of 10 plans built for it, by 1 pp or more at 4.
- **Built for mean shift**: overlap with the solve-built plans 11.500 to 21.500 % of parameters; solve_minus_pp in the overlap 1.70 to 8.66 pp (3 of 8 plans), against 5.10 to 19.30 pp on the solve's own plans (5 of 11); the solve is above mean shift at 8 of 8 plans built for it, by 1 pp or more at 3.

### Built for the solve

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.3` | 0.25 | 6,067,627 | 11.500 % | 0.342884 | 0.549923 | 0.600897 | 25.80 | 5.10 | 100.0 % |
| `budget_0.5` | 0.5 | 5,882,935 | 14.194 % | 0.334657 | 0.534175 | 0.600403 | 26.57 | 6.62 | 99.9 % |
| `budget_0.75` | 1 | 5,769,942 | 15.842 % | 0.327530 | 0.517723 | 0.598376 | 27.08 | 8.07 | 99.1 % |
| `budget_1.0` | 1.5 | 5,625,138 | 17.954 % | 0.309627 | 0.495436 | 0.595739 | 28.61 | 10.03 | 98.3 % |
| `budget_1.5` | 2 | 5,428,116 | 20.828 % | 0.271059 | 0.398538 | 0.591501 | 32.04 | 19.30 | 97.2 % |
| `budget_2.0` | 3 | 5,339,096 | 22.126 % | 0.258915 | 0.380581 | 0.588493 | 32.96 | 20.79 | 96.4 % |
| `budget_3.0` | 4, 5 | 5,127,352 | 25.215 % | 0.233763 | 0.334540 | 0.582501 | 34.87 | 24.80 | 95.0 % |
| `budget_5.0` | 7.5 | 4,776,826 | 30.327 % | 0.238848 | 0.250023 | 0.566413 | 32.76 | 31.64 | 90.5 % |
| `budget_7.5` | 10 | 4,364,216 | 36.346 % | 0.007483 | 0.015313 | 0.541886 | 53.44 | 52.66 | 90.1 % |
| `budget_10.0` | 15 | 4,140,781 | 39.604 % | 0.003383 | 0.003816 | 0.519841 | 51.65 | 51.60 | 86.5 % |
| `budget_15.0` | 20 | 3,672,224 | 46.439 % | 0.000002 | 0.000002 | 0.453107 | 45.31 | 45.31 | 75.4 % |

### Built for none

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.2` | 0.25 | 6,770,373 | 1.250 % | 0.598989 | n/a | 0.599472 | 0.05 | n/a | 27.0 % |
| `budget_0.5` | 0.5 | 6,603,975 | 3.677 % | 0.597414 | n/a | 0.599452 | 0.20 | n/a | 60.5 % |
| `budget_0.75` | 1 | 6,443,915 | 6.012 % | 0.596333 | n/a | 0.598123 | 0.18 | n/a | 40.3 % |
| `budget_1.0` | 1.5 | 6,406,553 | 6.557 % | 0.596389 | n/a | 0.598261 | 0.19 | n/a | 42.6 % |
| `budget_1.5` | 2 | 6,238,999 | 9.001 % | 0.592513 | n/a | 0.598148 | 0.56 | n/a | 68.2 % |
| `budget_2.0` | 3 | 6,129,709 | 10.595 % | 0.590075 | n/a | 0.596805 | 0.67 | n/a | 62.9 % |
| `budget_3.0` | 4, 5 | 5,993,869 | 12.576 % | 0.581424 | n/a | 0.597237 | 1.58 | n/a | 81.7 % |
| `budget_5.0` | 7.5 | 5,818,375 | 15.136 % | 0.557983 | n/a | 0.593682 | 3.57 | n/a | 83.4 % |
| `budget_7.5` | 10 | 5,596,297 | 18.375 % | 0.541610 | n/a | 0.592106 | 5.05 | n/a | 85.3 % |
| `budget_10.0` | 15, 20 | 5,415,975 | 21.005 % | 0.513892 | n/a | 0.588343 | 7.45 | n/a | 85.7 % |

### Built for mean shift

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.2` | 0.25 | 6,627,315 | 3.337 % | n/a | 0.598583 | 0.599990 | n/a | 0.14 | n/a |
| `budget_0.3` | 0.5 | 6,608,847 | 3.606 % | n/a | 0.598330 | 0.599452 | n/a | 0.11 | n/a |
| `budget_1.0` | 1 | 6,442,565 | 6.032 % | n/a | 0.596576 | 0.598123 | n/a | 0.15 | n/a |
| `budget_1.5` | 1.5, 2 | 6,304,103 | 8.051 % | n/a | 0.595934 | 0.597586 | n/a | 0.17 | n/a |
| `budget_2.0` | 3, 4 | 6,160,789 | 10.142 % | n/a | 0.591795 | 0.599587 | n/a | 0.78 | n/a |
| `budget_3.0` | 5 | 6,012,901 | 12.299 % | n/a | 0.580699 | 0.597745 | n/a | 1.70 | n/a |
| `budget_5.0` | 7.5, 10 | 5,767,279 | 15.881 % | n/a | 0.566181 | 0.594984 | n/a | 2.88 | n/a |
| `budget_10.0` | 15, 20 | 5,382,035 | 21.500 % | n/a | 0.503003 | 0.589558 | n/a | 8.66 | n/a |

## RF-DETR-Large

Dense: 0.56517 (box average precision), 33,933,218 parameters.

- **Built for none**: overlap with the solve-built plans 6.432 to 14.208 % of parameters; recovered_pct in the overlap 78.0 to 81.3 % (4 of 8 plans), against 76.9 to 81.0 % on the solve's own plans (4 of 8); the solve is above none at 8 of 8 plans built for it, by 1 pp or more at 7.
- **Built for mean shift**: overlap with the solve-built plans 6.432 to 15.609 % of parameters; solve_minus_pp in the overlap 3.91 to 9.80 pp (4 of 6 plans), against 5.22 to 14.14 pp on the solve's own plans (4 of 8); the solve is above mean shift at 6 of 6 plans built for it, by 1 pp or more at 6.

### Built for the solve

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.05` | 1.5 | 31,750,658 | 6.432 % | 0.490396 | 0.495754 | 0.547924 | 5.75 | 5.22 | 76.9 % |
| `budget_0.3` | 2 | 30,527,522 | 10.036 % | 0.455902 | 0.431977 | 0.544428 | 8.85 | 11.25 | 81.0 % |
| `budget_0.75` | 3 | 29,649,410 | 12.624 % | 0.445935 | 0.448306 | 0.542382 | 9.64 | 9.41 | 80.9 % |
| `budget_1.0` | 4 | 29,247,362 | 13.809 % | 0.422525 | 0.394071 | 0.535456 | 11.29 | 14.14 | 79.2 % |
| `budget_1.5` | 5 | 28,517,090 | 15.961 % | 0.381980 | 0.390497 | 0.526549 | 14.46 | 13.61 | 78.9 % |
| `budget_3.0` | 7.5, 10 | 27,057,682 | 20.262 % | 0.233002 | 0.295176 | 0.501698 | 26.87 | 20.65 | 80.9 % |
| `budget_5.0` | 15 | 25,675,234 | 24.336 % | 0.116764 | 0.199760 | 0.461040 | 34.43 | 26.13 | 76.8 % |
| `budget_7.5` | 20 | 24,371,842 | 28.177 % | 0.005446 | 0.089041 | 0.417424 | 41.20 | 32.84 | 73.6 % |

### Built for none

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.2` | 1, 1.5 | 33,059,186 | 2.576 % | 0.556076 | n/a | 0.561505 | 0.54 | n/a | 59.7 % |
| `budget_0.3` | 2 | 32,849,762 | 3.193 % | 0.548630 | n/a | 0.560698 | 1.21 | n/a | 73.0 % |
| `budget_0.5` | 3 | 32,308,130 | 4.789 % | 0.543162 | n/a | 0.560496 | 1.73 | n/a | 78.8 % |
| `budget_0.75` | 4 | 32,012,834 | 5.659 % | 0.540005 | n/a | 0.558983 | 1.90 | n/a | 75.4 % |
| `budget_1.5` | 5 | 31,319,282 | 7.703 % | 0.528480 | n/a | 0.557148 | 2.87 | n/a | 78.1 % |
| `budget_2.0` | 7.5 | 30,892,658 | 8.960 % | 0.512431 | n/a | 0.554844 | 4.24 | n/a | 80.4 % |
| `budget_3.0` | 10, 15 | 30,141,602 | 11.174 % | 0.490448 | n/a | 0.548697 | 5.82 | n/a | 78.0 % |
| `budget_5.0` | 20 | 29,112,146 | 14.208 % | 0.416361 | n/a | 0.537373 | 12.10 | n/a | 81.3 % |

### Built for mean shift

| cell | targets (pp) | parameters | removed | no repair | mean shift | solve | solve − no repair (pp) | solve − mean shift (pp) | recovered |
|---|---|---|---|---|---|---|---|---|---|
| `budget_0.3` | 4 | 32,242,754 | 4.982 % | n/a | 0.533236 | 0.559084 | n/a | 2.58 | n/a |
| `budget_0.5` | 5 | 31,984,370 | 5.743 % | n/a | 0.526726 | 0.555311 | n/a | 2.86 | n/a |
| `budget_1.5` | 7.5 | 30,999,794 | 8.645 % | n/a | 0.504899 | 0.543966 | n/a | 3.91 | n/a |
| `budget_2.0` | 10 | 30,585,314 | 9.866 % | n/a | 0.491811 | 0.542159 | n/a | 5.03 | n/a |
| `budget_3.0` | 15 | 29,793,170 | 12.201 % | n/a | 0.470117 | 0.539325 | n/a | 6.92 | n/a |
| `budget_5.0` | 20 | 28,636,658 | 15.609 % | n/a | 0.428323 | 0.526312 | n/a | 9.80 | n/a |

