# `results_final/`: the measured evidence, one directory per network

Every number the thesis prints is stated in [`RESULTS.md`](RESULTS.md) or in a generated table it
names. This file says where a result is; `RESULTS.md` says what it means.

```
results_final/
  RESULTS.md                     every number the thesis prints, with its source
  <network>/                     simplecnn, resnet20, yolo_nas_pose_n, rfdetr_large
    manifest.json                what exists for this network, with file digests
    sensitivity/                 the single-layer measurements; `none/` and `mean_shift/` hold the
                                 same grid under those two variants
    plans/                       candidates.json and one plan_tau<t>.json per accuracy target
    allocated/budget_<b>/        one directory per measured plan: a CSV row per repair variant
    diagnostics/                 conditional covariance and other measurements without a score
  cross_model/
    conditional_predictability/  recovery_table_<network>.{json,md}
    derived_tables/              the tables the scripts compute from the measurements
  _migration/                    where files recorded under an older path are now
```

## Finding a result

Start from `<network>/manifest.json`. It names the pretrained source, the dense reference, the filter
scores, every sensitivity table, every plan, and every measured plan with the repair variants it has.

## Reading it correctly

- **Operation counts are not in the CSV files.** Their `macs_*` and `mac_*_red_pct` columns come from
  a simpler counter used during the runs. Every operation count and reduction the thesis prints comes
  from `cross_model/derived_tables/mac_costs.json`.
- **The planning split is not the evaluation split.** Sensitivity tables and `candidates.json` are
  measured on images used to choose the plans. Reported scores come from `allocated/`.
- **Paths go through `thesis/results_layout.py`.** It is the only module that knows this layout. A
  result records the plan file it ran and that record is never rewritten, so
  `results_layout.resolve_legacy` maps an older path to the current one, using
  `_migration/mapping.json`.
- **The inputs exist once.** The sensitivity tables of ResNet-20 and both detectors are in
  `../pipeline/`; SimpleCNN's are in `simplecnn/sensitivity/`. Each manifest gives the path and the
  digest.
