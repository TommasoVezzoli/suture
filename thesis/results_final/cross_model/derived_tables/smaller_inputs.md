# The same checkpoints at a smaller input

DERIVED by `scripts/smaller_inputs.py table`; regenerate, never edit. Dense networks, evaluation split; multiply-accumulates by `flops.aten_macs`; pruned points are the solve's score at every allocated point of both objectives (`objective_points.json`).

## RF-DETR-Large (box average precision)

| input (px) | parameters | multiply-accumulates | removed | score | loss (pp) |
|---|---|---|---|---|---|
| 704 | 33,933,218 | 62,783,389,696 | 0.000 % | 0.565170 | 0.00 |
| 576 | 33,933,218 | 39,412,432,896 | 37.225 % | 0.547036 | 1.81 |
| 512 | 33,933,218 | 30,479,970,304 | 51.452 % | 0.531355 | 3.38 |

- params objective: 7 of 8 pruned points dominated by a smaller input; not dominated: `budget_0.05` (7.270 %, 0.547924)
- macs objective: 6 of 7 pruned points dominated by a smaller input; not dominated: `budget_0.02` (6.791 %, 0.548807)

## YOLO-NAS-Pose-N (OKS average precision)

| input (px) | parameters | multiply-accumulates | removed | score | loss (pp) |
|---|---|---|---|---|---|
| 640 | 6,856,107 | 9,368,891,200 | 0.000 % | 0.600780 | 0.00 |
| 576 | 6,856,107 | 7,588,801,872 | 19.000 % | 0.592606 | 0.82 |
| 512 | 6,856,107 | 5,996,090,368 | 36.000 % | 0.580257 | 2.05 |

- params objective: 7 of 11 pruned points dominated by a smaller input; not dominated: `budget_0.3` (6.221 %, 0.600897), `budget_0.5` (6.818 %, 0.600403), `budget_0.75` (7.776 %, 0.598376), `budget_1.0` (8.213 %, 0.595739)
- macs objective: 5 of 7 pruned points dominated by a smaller input; not dominated: `budget_1.0` (9.496 %, 0.600779), `budget_1.5` (11.590 %, 0.592883)

