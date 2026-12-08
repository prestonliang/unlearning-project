#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
CHECKPOINT=checkpoints/baselines/mnist_full_seed_42.pt
REFERENCE=checkpoints/baselines/mnist_exclude_class_3_seed_42.pt
OUT=checkpoints
ANALYSIS=analysis
TARGET=3
SEED=42
PLAN="$ANALYSIS/batch_plan.tsv"
MODE=${1:-}
case "$MODE" in preliminary|lr|batch) ;; *) echo "Usage: bash $0 {preliminary|lr|batch}"; exit 2;; esac
for f in "$CHECKPOINT" "$REFERENCE"; do [[ -s "$f" ]] || { echo "Missing checkpoint: $f"; exit 1; }; done
mkdir -p "$OUT" "$ANALYSIS"
# Lock the experiment root to the shared baseline files.
# Compare hashes only, allowing baseline files to be relocated.
# Only the first two baseline hash records are required.
identity="$($PYTHON - "$CHECKPOINT" "$REFERENCE" <<'PY'
import hashlib, sys
from pathlib import Path
for name in sys.argv[1:3]:
    print(hashlib.sha256(Path(name).read_bytes()).hexdigest(), name)
PY
)"
if [[ -f "$OUT/baseline_identity.txt" ]]; then
    [[ "$(awk 'NR <= 2 {print $1}' "$OUT/baseline_identity.txt")" == "$(printf '%s\n' "$identity" | awk 'NR <= 2 {print $1}')" ]] || { echo 'Baseline changed: use a fresh experiment directory.'; exit 1; }
else
    printf '%s\n' "$identity" > "$OUT/baseline_identity.txt"
fi
run_exp() {
    local stage=$1 method=$2 lr=$3 epochs=$4 batch=$5
    local dir="$OUT/$stage/${method}_lr${lr}_e${epochs}_bs${batch}"
    if [[ -f "$dir/.complete" ]] && compgen -G "$dir/results/*.json" > /dev/null && compgen -G "$dir/checkpoints/*.pt" > /dev/null; then
        echo "Already completed: $dir"; return
    fi
    mkdir -p "$dir"
    echo "=== $stage | $method | lr=$lr | epochs=$epochs | batch=$batch ==="
    "$PYTHON" main.py unlearn --checkpoint "$CHECKPOINT" --method "$method" \
      --target-class "$TARGET" --epochs "$epochs" --batch-size "$batch" \
      --learning-rate "$lr" --seed "$SEED" --output-dir "$dir" 2>&1 | tee "$dir/train.log"
    compgen -G "$dir/results/*.json" > /dev/null && compgen -G "$dir/checkpoints/*.pt" > /dev/null || { echo "Missing outputs: $dir"; exit 1; }
    touch "$dir/.complete"
}
case "$MODE" in
 preliminary)
    for method in gradient_ascent random_relabel retain_finetune; do
        run_exp preliminary "$method" 1e-5 10 64
    done
    ;;
 lr)
    # Ensure the preliminary runs exist; reuse GA and RR trajectories.
    for method in gradient_ascent random_relabel retain_finetune; do
        [[ -f "$OUT/preliminary/${method}_lr1e-5_e10_bs64/.complete" ]] || { echo 'Run preliminary first.'; exit 1; }
    done
    for lr in 5e-6 2e-5; do run_exp lr_sweep gradient_ascent "$lr" 10 64; done
    for lr in 5e-5 1e-4 5e-4 1e-3; do run_exp lr_sweep random_relabel "$lr" 10 64; done
    # RFT needs a 20-epoch trajectory; start from baseline, not the epoch-10 weights.
    for lr in 1e-5 1e-4 5e-4 1e-3; do run_exp lr_sweep retain_finetune "$lr" 20 64; done
    ;;
 batch)
    [[ -s "$PLAN" ]] || { echo "Run the notebook after LR sweep to generate $PLAN"; exit 1; }
    # Validate plan, including source hashes and expected methods, before any training.
    batch_rows="$("$PYTHON" - "$PLAN" "$OUT/baseline_identity.txt" <<'PY'
import csv,sys,math
from pathlib import Path
rows=list(csv.DictReader(open(sys.argv[1]), delimiter='\t'))
expected={'gradient_ascent':10,'random_relabel':10,'retain_finetune':20}
assert len(rows)==3 and {r['method'] for r in rows}==set(expected), 'Need exactly one selected LR per method'
ids=Path(sys.argv[2]).read_text().splitlines()
for r in rows:
    assert r['source_sha256']==ids[0].split()[0] and r['reference_sha256']==ids[1].split()[0]
    assert int(r['max_epochs'])==expected[r['method']] and math.isfinite(float(r['learning_rate'])) and float(r['learning_rate'])>0
for r in rows:
    print(r['method'], r['learning_rate'], r['max_epochs'], sep='\t')
PY
)"
    while IFS=$'\t' read -r method lr epochs; do
        for batch in 32 128; do run_exp batch_sweep "$method" "$lr" "$epochs" "$batch"; done
        # Preserve Preston's original batch-size comparison if not in selected GA trajectory.
        if [[ "$method" == gradient_ascent ]] && ! "$PYTHON" -c 'import sys;sys.exit(float(sys.argv[1]) != 1e-5)' "$lr"; then
            run_exp ga_report gradient_ascent 1e-5 5 128
        fi
    done <<< "$batch_rows"
    ;;
esac
echo "Completed stage: $MODE"
