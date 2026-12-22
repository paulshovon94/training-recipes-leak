#!/usr/bin/env bash
# SDXL follow-up: 27 SDXL LoRA models (bank 0's grid on the SDXL base, 1024 px), fingerprints for all three
# encoders, within-SDXL recovery, zero-shot SD 1.5 -> SDXL transfer, and the combined SD 1.5 + SDXL detector.
# Run scripts/reproduce_main.sh first: the SDXL dataloaders reuse the SD 1.5 label mappings and the transfer
# evaluations train on the SD 1.5 bank.
#
#   bash scripts/reproduce_sdxl.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export HPLEAK_DATA_ROOT="${HPLEAK_DATA_ROOT:-$REPO/data_root}"
GPUS="${GPUS:-$(nvidia-smi -L | wc -l | tr -d '[:space:]')}"
L="$HPLEAK_DATA_ROOT"
CFG="$L/sdxl_bank14"
SUMMARY="$CFG/bank14_summary.csv"
SDXL="$REPO/code/sdxl"
cd "$REPO/code"

[[ -f "$SUMMARY" ]] || python "$SDXL/make_bank14.py" --out-root "$CFG"
RANGE="$(python - "$SUMMARY" <<'PY'
import csv, sys
idx = sorted(int(r["model_index"]) for r in csv.DictReader(open(sys.argv[1])))
print(f"{idx[0]}-{idx[-1]}")
PY
)"

torchrun --nproc_per_node="$GPUS" "$SDXL/train_sdxl_lora.py" --model_indices $RANGE \
    --config-summary "$SUMMARY" --output-root "$L/shadows_sdxl"
python adapter_stats.py --shadows-root "$L/shadows_sdxl" --banks bank14 --assert-trained
torchrun --nproc_per_node="$GPUS" "$SDXL/query_sdxl.py" --model_indices $RANGE \
    --config-summary "$SUMMARY" --shadows-root "$L/shadows_sdxl" --output-root "$L/queries_sdxl"

for ENC in dinov2 clip deit; do
  case "$ENC" in dinov2) S=create_model_features.py ;; *) S="create_model_features_${ENC}.py" ;; esac
  torchrun --nproc_per_node="$GPUS" "$S" --model_indices $RANGE \
      --config-summary "$SUMMARY" --queries-root "$L/queries_sdxl" --output-root "$L/features_sdxl"
  MAP="$L/features/$ENC/gen/label_mappings.json"            # written by the cross-architecture evaluation
  [[ -f "$MAP" ]] || MAP="$L/features/$ENC/label_mappings.json"
  python create_dataloader.py --encoder "$ENC" --features-root "$L/features_sdxl" --config-summary "$SUMMARY" \
      --banks bank14 --shadows-root "$L/shadows_sdxl" --reuse-mappings "$MAP" --out-dir "$L/features_sdxl/$ENC/gen"
done

for ENC in dinov2 clip deit; do
  python "$SDXL/within_sdxl_cv.py" --encoder "$ENC"      # within-SDXL recovery (1000-permutation test)
  python "$SDXL/eval_sdxl.py" --encoder "$ENC"           # zero-shot SD 1.5 -> SDXL transfer
done
echo "Results: $L/experiments/sdxl/"
