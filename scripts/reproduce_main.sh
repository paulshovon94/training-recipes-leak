#!/usr/bin/env bash
# End-to-end reproduction of the main results on Stable Diffusion 1.5:
#   - headline recovery (297 LoRA models, 3-fold x 10-repeat model-level CV, 1000-permutation test)
#   - held-out victim transfer (train bank0+bank1, test bank3)
#   - LoRA vs. full fine-tuning (27 full + 27 LoRA, balanced)
# for the DINOv2, CLIP and DeiT encoders.
#
#   bash scripts/reproduce_main.sh                  # everything (GPU stages, then CPU evaluation)
#   STAGE=eval bash scripts/reproduce_main.sh       # evaluation only (fingerprints already extracted)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export HPLEAK_DATA_ROOT="${HPLEAK_DATA_ROOT:-$REPO/data_root}"
STAGE="${STAGE:-all}"
cd "$REPO/code"

if [[ "$STAGE" == "all" ]]; then
  # 1-3: recipe grid, frozen fine-tuning corpus (one copy per bank), probe suite
  python generate_configs.py --force --banks \
      bank0 bank1 bank2 bank3 bank4 bank5 bank6 bank7 bank8 bank9 bank10 bank11 bank12 bank13
  for B in bank0 bank1 bank2 bank3; do python prepare_corpus.py --bank "$B"; done
  python prepare_probe_suite.py
  # 4-7: shadows, queries, fingerprints
  # bank1/bank3 also contain an SGD half that does not train at those learning rates; the paper excludes it at the
  # dataloader stage (--exclude-label optimizer=sgd), so the adapter integrity gate is skipped for those two banks.
  bash "$REPO/scripts/train_query_featurise.sh" bank0
  GATE=0 bash "$REPO/scripts/train_query_featurise.sh" bank1
  GATE=0 bash "$REPO/scripts/train_query_featurise.sh" bank3
  bash "$REPO/scripts/train_query_featurise.sh" bank2
fi

# 8-9: dataloaders and attack evaluation (CPU)
MODELS="nn nn2 rf logreg xgb"
for ENC in dinov2 clip deit; do
  F="$HPLEAK_DATA_ROOT/features/$ENC"
  python create_dataloader.py --encoder "$ENC" --banks bank0 bank1 bank3 --exclude-label optimizer=sgd
  python create_dataloader.py --encoder "$ENC" --banks bank0 bank1 bank2 bank3 --exclude-label optimizer=sgd \
      --out-dir "$F/method"
  python experiment.py --encoder "$ENC" --models $MODELS --seed 42                               # headline -> $F/results.json
  python experiment.py --encoder "$ENC" --models $MODELS --seed 42 \
      --train-banks bank0 bank1 --test-banks bank3 --n-repeats 5 --out "$F/results_transfer.json"  # held-out
  python experiment.py --encoder "$ENC" --models $MODELS --seed 42 --method-head-balanced \
      --dataloader "$F/method/dataloader.csv" --label-mappings "$F/method/label_mappings.json" \
      --out "$F/method/results_method.json"                                                        # method
done
echo "Results: $HPLEAK_DATA_ROOT/features/<encoder>/{results.json,results_transfer.json,method/results_method.json}"
