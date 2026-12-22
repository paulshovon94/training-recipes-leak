#!/usr/bin/env bash
# GPU stages for one shadow bank: train -> integrity gate -> query -> fingerprints (all three encoders).
#
#   bash scripts/train_query_featurise.sh bank0
#   GPUS=4 bash scripts/train_query_featurise.sh bank2                 # full fine-tuning bank
#   GATE=0 bash scripts/train_query_featurise.sh bank1                  # skip the adapter integrity gate
#
# Each torchrun process trains/queries an independent strided share of the bank (no DDP).
set -euo pipefail
BANK="${1:?usage: train_query_featurise.sh <bank> [--where COLUMN=VALUE]}"
shift
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export HPLEAK_DATA_ROOT="${HPLEAK_DATA_ROOT:-$REPO/data_root}"
GPUS="${GPUS:-$(nvidia-smi -L | wc -l | tr -d '[:space:]')}"
cd "$REPO/code"

RANGE="$(python "$REPO/scripts/bank_range.py" "$BANK" "$@")"
METHOD="$(python - "$BANK" <<'PY'
import csv, sys
print(next(r["fine_tune_method"] for r in csv.DictReader(open("config_summary.csv")) if r["bank"] == sys.argv[1]))
PY
)"
TRAINER=train_shadow_model_lora.py
[[ "$METHOD" == "full" ]] && TRAINER=train_shadow_model_full.py

echo "== $BANK ($METHOD) models $RANGE on $GPUS GPU(s)"
torchrun --nproc_per_node="$GPUS" "$TRAINER" --model_indices $RANGE
if [[ "$METHOD" == "lora" && "${GATE:-1}" == "1" ]]; then python adapter_stats.py --banks "$BANK" --assert-trained; fi
torchrun --nproc_per_node="$GPUS" query_shadows.py --model_indices $RANGE
for SCRIPT in create_model_features.py create_model_features_clip.py create_model_features_deit.py; do
  torchrun --nproc_per_node="$GPUS" "$SCRIPT" --model_indices $RANGE
done
