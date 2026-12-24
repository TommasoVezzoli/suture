#!/usr/bin/env bash
# =============================================================================
# remeasure.sh: measure every result of a network again, from the wiring to the
# diagnostics. IT DELETES the committed results of that network first.
#
# Steps 0-5 and 7 per network, in the order given, then the unrepaired and mean-shift
# sensitivity tables of ResNet-20, YOLO-NAS-Pose-N and RF-DETR-Large, which only the
# mechanism table reads and so run last. PYTHON names the interpreter.
#
#   bash scripts/remeasure.sh cuda rfdetr_large yolo_nas_pose_n
#   bash scripts/remeasure.sh cpu simplecnn resnet20
#
# A failed step is recorded and the chain moves on; only the steps that need its
# output are skipped. One line per step goes to logs/remeasure.log, the full
# output to logs/<model>.<step>.log. Relaunching a network starts it from
# scratch (step 0), unless FROM=4, which keeps its wiring, panel and sensitivity
# tables and redoes the calibration check and steps 4, 5 and 7 only:
#
#   FROM=4 bash scripts/remeasure.sh cuda rfdetr_large
#
# FROM=mech deletes nothing and runs only what the mechanism table reads: the
# unrepaired and mean-shift tables and the conditional covariance:
#
#   FROM=mech bash scripts/remeasure.sh cuda rfdetr_large
#
# FROM=macs deletes nothing and runs the multiply-accumulate allocation objective:
# the single-layer operation counts, then plans and cells under _macs:
#
#   FROM=macs bash scripts/remeasure.sh cuda rfdetr_large yolo_nas_pose_n
#
# Do not change the code while it runs: every evaluation imports it again.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

DEVICE=${1:?usage: [FROM=4] remeasure.sh cuda|cpu <model>...}; shift
FROM=${FROM:-0}; case $FROM in 0|4|mech|macs) ;; *) echo "FROM must be 0, 4, mech or macs"; exit 2 ;; esac
# The allocation objective: the protocol's (parameters) unless FROM=macs.
if [ "$FROM" = macs ]; then PL=plans_macs; AL=allocated_macs; OBJ="--objective macs"
else PL=plans; AL=allocated; OBJ=""; fi
PY="${PYTHON:-python} -u"; DEV="--device $DEVICE"
SEL="--ridge-form relative --metric obc_greedy"
GRID="0.02 0.05 0.1 0.15 0.2 0.3 0.5 0.75 1 1.5 2 3 5 7.5 10 15"
ARMS="none mean_shift mean_var full full_var"
mkdir -p logs; SUM=logs/remeasure.log; FAILS=0

note() {  # one line in the summary
    printf '%s  %-16s %s\n' "$(date '+%F %T')" "$M" "$1" | tee -a "$SUM"
}

step() {  # step <label> <log> <command...>: run it, keep its output, record the outcome
    local label=$1 log=$2 t0=$SECONDS rc; shift 2
    echo "### $(date '+%F %T') $*" >> "$log"
    "$@" < /dev/null 2>&1 | tee -a "$log"; rc=${PIPESTATUS[0]}
    if [ "$rc" = 0 ]; then note "$(printf '%-26s ok  %d min' "$label" $(( (SECONDS - t0) / 60 )))"
    else FAILS=$((FAILS + 1)); note "$(printf '%-26s FAILED (%s), see %s' "$label" "$rc" "$log")"; fi
    return "$rc"
}

setup() {  # the per-network settings; the inputs directory comes from results_layout
    SEEDS=""; PROBE=""; TAUS="0.25 0.5 1 1.5 2 3 4 5 7.5 10 15 20"
    case $M in
        simplecnn)       P=filter_scores_simplecnn.json; PROBE="--probe-batches 16 --probe-batch 16" ;;
        resnet20)        P=filter_scores_resnet20.json;  PROBE="--probe-batches 16 --probe-batch 16"; SEEDS="--seeds 0" ;;
        yolo_nas_pose_n) P=filter_scores_yolo.json ;;
        rfdetr_large)    P=filter_scores_rfdetr_large.json; TAUS="1 1.5 2 3 4 5 7.5 10 15 20" ;;
        *) FAILS=$((FAILS + 1)); note "unknown model, skipped"; return 1 ;;
    esac
    IN=$($PY -c "from thesis.results_layout import inputs_dir, ROOT; print(inputs_dir('$M').relative_to(ROOT))") || return 1
    P=$IN/$P; W=$IN/prunable_$M.json
}

plans() {  # 4. the first target measures the candidate ladder, the others read it
    local C=results_final/$M/$PL/candidates.json t flag
    mkdir -p results_final/$M/$PL
    for t in $TAUS; do
        if [ -f "$C" ]; then flag="--candidates $C"; else flag="--candidates-out $C"; fi
        step "4 plan tau$t $PL" logs/$M.4.log $PY ../scripts/build_plan.py --model $M --sensitivity $IN/sensitivity_$M.csv \
            --wiring $W $SEL --scores $P --target-damage-pp $t --budget-grid $GRID $flag $OBJ $DEV \
            --out results_final/$M/$PL/plan_tau$t.json || [ -f "$C" ] || return 1
    done
}

cells() {  # 5. one allocated cell per distinct plan, all five variants
    local b plan
    $PY - "$M" "$PL" > logs/$M.cells.txt <<'EOF'
import glob, json, sys
seen = {}
for p in sorted(glob.glob(f"results_final/{sys.argv[1]}/{sys.argv[2]}/plan_tau*.json")):
    seen.setdefault(json.load(open(p))["operating_point"]["penalty_budget_pp"], p)
for b, p in sorted(seen.items()):
    print(b, p)
EOF
    while read -r b plan; do
        step "5 cell budget_$b $AL" logs/$M.5.log $PY ../scripts/ladder.py --model $M --plan-json $plan $SEL \
            --scores $P --arms $ARMS $SEEDS $DEV --out-dir results_final/$M/$AL/budget_$b
    done < logs/$M.cells.txt
}

calibration() {  # 1b. the size rule (docs/PROTOCOL.md §3.1) on every admitted producer; a disagreement stops the network
    case $M in simplecnn) return 0 ;; esac   # four times its draw exceeds the CIFAR pool
    step "1b calibration size" logs/$M.1.log $PY scripts/calibration_check.py --model $M --admitted \
        --max-multiple 4 $DEV
}

diagnostics() {  # 7. at the cells the manifest's rule picks (most compressed under 5 and under 10 pp)
    local b s pb
    # Only on a fresh manifest: the one on disk still names the cells step 0 deleted.
    if step "7 manifest" logs/$M.7.log $PY scripts/build_result_manifests.py --models $M --no-readme; then
        # The operation counter runs with autograd on: one operating point per process.
        for b in $($PY -c "import sys; sys.path.insert(0, 'scripts'); from arch_profile import _diagnostic_budgets as d; print(*d('$M'))" 2>>logs/$M.7.log); do
            step "7 arch profile $b" logs/$M.7.log $PY scripts/arch_profile.py --model $M --budget $b $DEV
        done
        step "7 propagation" logs/$M.7.log $PY scripts/activation_propagation.py --model $M $DEV $PROBE
    fi
    covariance
    case $M in
        yolo_nas_pose_n)   # the single-layer trace at two probe sizes
            for pb in 32 64; do
                step "7 single layer pb$pb" logs/$M.7.log $PY scripts/activation_propagation.py --model $M \
                    --single-layer backbone.stage4.downsample.rbr_reparam --ratio 0.5 --probe-batches $pb --probe-batch 2 $DEV
            done
            # the same cut's task score, from the plan the trace wrote
            step "7 single layer cell" logs/$M.7.log $PY ../scripts/ladder.py --model $M \
                --plan-json results_final/$M/plans/plan_single_backbone_stage4_downsample_rbr_reparam_r0.5.json \
                $SEL --scores $P --arms none full $DEV --out-dir results_final/$M/single_layer/stage4_downsample_r0.5
            step "7 probe convergence" logs/$M.7.log $PY scripts/probe_convergence.py --model $M ;;
    esac
}

covariance() {  # 7. the conditional covariance the mechanism table reads, once per checkpoint
    case $M in
        resnet20)
            for s in 0; do
                step "7 covariance seed$s" logs/$M.7.log $PY scripts/conditional_covariance.py --model $M --wiring $W \
                    --scores $P --metric obc_greedy --ridge-form relative --seed $s $DEV \
                    --out results_final/$M/diagnostics/conditional_covariance_seed$s.json
            done ;;
        yolo_nas_pose_n|rfdetr_large)
            step "7 covariance" logs/$M.7.log $PY scripts/conditional_covariance.py --model $M --wiring $W \
                --scores $P --metric obc_greedy --ridge-form relative $DEV \
                --out results_final/$M/diagnostics/conditional_covariance.json ;;
    esac
}

network() {  # steps 0-5 and 7 for $M; with FROM=4, steps 4, 5 and 7 only
    setup || return 1
    # 0. clear the old results (the calibration checks stay)
    find results_final/$M/plans -name '*.json' -delete 2>/dev/null
    rm -rf results_final/$M/allocated results_final/$M/single_layer
    find results_final/$M/diagnostics -type f ! -name 'calibration_check_*' -delete 2>/dev/null
    if [ "$FROM" = 4 ]; then
        calibration || return 1
        plans && cells
        diagnostics
        return
    fi
    rm -f $IN/sensitivity_$M.csv $IN/cell.json $IN/dense_$M.json $P $IN/*.reachability.json
    rm -rf results_final/$M/sensitivity/none results_final/$M/sensitivity/mean_shift
    # 1. wiring (RF-DETR-Large only; the others keep theirs)
    if [ "$M" = rfdetr_large ]; then
        step "1 wiring" logs/$M.1.log $PY ../scripts/admission.py --model $M --probe-ratio 0.5 $DEV --out-dir $IN || return 1
    fi
    calibration || return 1
    # 2. selector panel, on the repair's own calibration draw
    step "2 panel" logs/$M.2.log $PY ../scripts/filter_scores.py --model $M $SEEDS --metrics obc_greedy l2 --wiring $W \
        --ridge-form relative $DEV --out $P || return 1
    # 3. sensitivity table, repaired, on the planning split; then 4 and 5, which need it
    if step "3 sensitivity full" logs/$M.3.log $PY ../scripts/sensitivity.py --model $M $SEEDS --split planning --arm full \
           --keep-points 7 $SEL --scores $P $DEV --out-dir $IN; then
        plans && cells
    fi
    diagnostics
}

extras() {  # 3, continued: the unrepaired and mean-shift tables, for the mechanism table
    local arm
    setup || return 1
    [ -f "$P" ] || { note "no panel, extra tables skipped"; return 1; }
    for arm in none mean_shift; do
        step "3 sensitivity $arm" logs/$M.3.log $PY ../scripts/sensitivity.py --model $M $SEEDS --split planning --arm $arm \
            --keep-points 7 $SEL --scores $P $DEV --out-dir results_final/$M/sensitivity/$arm
    done
}

M=-
{ echo "=== $(date '+%F %T')  remeasure FROM=$FROM $DEVICE $*"
  md5sum ~/.cache/torch/hub/checkpoints/yolo_nas_pose_n_coco_pose.pth ~/.cache/torch/hub/checkpoints/rf-detr-large-2026.pth \
         ../networks/simplecnn/checkpoints/*.pt ../networks/resnet20/checkpoints/*.pt 2>/dev/null; } | tee -a "$SUM"
if [ "$FROM" = mech ]; then
    for M in "$@"; do extras; covariance; done   # independent: one failing does not skip the other
elif [ "$FROM" = macs ]; then
    for M in "$@"; do
        setup || continue
        step "4 single-layer MACs" logs/$M.4.log $PY scripts/single_layer_macs.py --model $M $DEV || continue
        plans && cells
    done
else
    for M in "$@"; do network; done
    [ "$FROM" = 4 ] || for M in "$@"; do case $M in resnet20|yolo_nas_pose_n|rfdetr_large) extras ;; esac; done
fi
M=-; note "finished, $FAILS failed step(s)"
