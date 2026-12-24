# Orders under both rules: calibration draws and evaluation images

DERIVED by `scripts/eval_bootstrap.py table`; regenerate, never edit. an order is read where the margin keeps its sign in every calibration draw and its 95 % paired-bootstrap interval over the evaluation images excludes zero.

## simplecnn

| objective, pair | points | read ahead (params removed %) | read behind | held in every draw only | largest margin read (pp) |
|---|---|---|---|---|---|
| params full_var-full | 9 | 0:  | 0:  | 6 | None |
| params full_var-mean_var | 1 | 0:  | 0:  | 1 | None |
| params full_var-mean_shift | 1 | 0:  | 0:  | 1 | None |
| params full_var-none | 1 | 0:  | 0:  | 1 | None |
| params full-mean_var | 1 | 0:  | 0:  | 1 | None |
| params full-mean_shift | 1 | 0:  | 0:  | 1 | None |
| params full-none | 1 | 0:  | 0:  | 1 | None |
| params mean_var-mean_shift | 1 | 0:  | 0:  | 0 | None |
| params mean_var-none | 1 | 0:  | 0:  | 1 | None |
| params mean_shift-none | 1 | 0:  | 0:  | 1 | None |
| macs full_var-full | 9 | 0:  | 0:  | 6 | None |
| macs full_var-mean_var | 1 | 0:  | 0:  | 1 | None |
| macs full_var-mean_shift | 1 | 0:  | 0:  | 1 | None |
| macs full_var-none | 1 | 0:  | 0:  | 1 | None |
| macs full-mean_var | 1 | 0:  | 0:  | 1 | None |
| macs full-mean_shift | 1 | 0:  | 0:  | 1 | None |
| macs full-none | 1 | 0:  | 0:  | 1 | None |
| macs mean_var-mean_shift | 1 | 0:  | 0:  | 0 | None |
| macs mean_var-none | 1 | 0:  | 0:  | 1 | None |
| macs mean_shift-none | 1 | 0:  | 0:  | 1 | None |

## resnet20

| objective, pair | points | read ahead (params removed %) | read behind | held in every draw only | largest margin read (pp) |
|---|---|---|---|---|---|
| params full_var-full | 10 | 3: 34.848, 38.875, 46.291 | 0:  | 5 | 1.57 |
| macs full_var-full | 10 | 5: 9.047, 22.141, 23.415, 29.349, 34.436 | 0:  | 4 | 3.62 |

## yolo_nas_pose_n

| objective, pair | points | read ahead (params removed %) | read behind | held in every draw only | largest margin read (pp) |
|---|---|---|---|---|---|
| params full_var-full | 11 | 4: 30.327, 36.346, 39.604, 46.439 | 3: 11.500, 14.194, 15.842 | 3 | 0.7318 |
| macs full_var-full | 7 | 3: 20.384, 24.843, 27.064 | 1: 11.859 | 2 | 1.7493 |

## rfdetr_large

| objective, pair | points | read ahead (params removed %) | read behind | held in every draw only | largest margin read (pp) |
|---|---|---|---|---|---|
| params full_var-full | 8 | 1: 28.177 | 0:  | 4 | 0.2368 |
| macs full_var-full | 7 | 2: 17.203, 21.313 | 0:  | 3 | 0.3754 |
| macs mean_shift-none | 2 | 0:  | 1: 7.291 | 1 | -0.9059 |

