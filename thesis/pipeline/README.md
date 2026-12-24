# `pipeline/`: the measured inputs of ResNet-20, YOLO-NAS-Pose-N and RF-DETR-Large

One directory per network, holding what its plans are built from. SimpleCNN's inputs are in
`results_final/simplecnn/sensitivity/`.

| file | what it is |
|---|---|
| `sensitivity_<network>.csv` | what cutting each layer alone costs, on the planning split |
| `cell.json` | the settings that table was measured under: filter scores, ridge, depths, split |
| `prunable_<network>.json` | the prunable layers and the layers that read them |
| `dense_<network>.json` | the original network's score on the **planning** split, from which the table's losses are measured. It is several points above the reported score, because the planning images come from the set the network was trained on |
| `filter_scores_*.json` | the filter scores |
| `admission_rfdetr_large.json` | RF-DETR-Large's record of accepted and refused layers |

`cell.json` and `prunable_<network>.json` are looked up beside the sensitivity table, so keep the
files together. `thesis/results_layout.py` resolves the directory of each network (`inputs_dir`,
`cell_path`, `wiring_path`). The reported dense scores are in `results_final/RESULTS.md`.
