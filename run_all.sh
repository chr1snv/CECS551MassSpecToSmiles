#!/usr/bin/env bash
# Runs the full pipeline in order. Steps communicate through cached files in kaggle/working/v9_cache/.
set -euo pipefail
export CASMI_PATH_MODE=${CASMI_PATH_MODE:-relative}   # relative -> ./kaggle/input, ./kaggle/working
cd "$(dirname "$0")/src"
for step in EnvAndInputs SpectralLibraryAndRank1Guard DreaMSAndFPNetRetrieval \
            ConditionalBricsMutator ForwardSimulators LightGBMReranker SubmissionPipeline; do
  echo "=== $step ==="; python "$step.py"
done
echo "Done -> kaggle/working/submission.csv"
