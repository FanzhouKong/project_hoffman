#!/bin/bash
# FAME ladder check (2026-11-30): the DeepCPR fatty-acid runs (37-FAME mix, m/z 35-800) as they are, and cut to
# m/z >= 85 (the start of the FiehnLib GC-TOF method's range, where the FAME base peak m/z 74 is not acquired);
# Mosa in GC-MS mode with the mix's saturated FAMEs as the ladder; the truth from the raw traces.
#   cd .worktrees/gc && sbatch scripts/61_fame_ladder_check.sbatch
# Writes $MAIN/data/mzml/DEEPCPR_GC/fa_asis{,_ge85}/, $MAIN/results/gc_fame_ladder/{full,ge85,truth.tsv}.
#SBATCH --job-name=fame-ladder
#SBATCH --account=metabolomicsgrp        # group pool
#SBATCH --partition=high                 # not preemptible
#SBATCH --time=01:00:00                  # 10 small runs; minutes
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/fame-ladder-%j.out # %j: one writer per log on Quobyte
#SBATCH --error=logs/fame-ladder-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || { echo "NO_MOUNT $(hostname)"; exit 9; }
MAIN=${MAIN:-/quobyte/metabolomicsgrp/fanzhou/hoffmann}
PY=$MAIN/envs/peak3d/bin/python
RAW="$MAIN/data/raw/DEEPCPR_GC/data/fatty acids"
RES=$MAIN/results/gc_fame_ladder
CORES=${SLURM_CPUS_PER_TASK:-4}
CARBONS=${CARBONS:-8,10-18,20-24}
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/.numba" MPLCONFIGDIR="${TMPDIR:-/tmp}/.mpl"
mkdir -p "$RES"

$PY bench/gc/diag/fame_ladder_truth.py "$RAW" "$RES/truth.tsv"
for v in full ge85; do
  MZML=$MAIN/data/mzml/DEEPCPR_GC/fa_asis$([ $v = ge85 ] && echo _ge85 || true)
  mkdir -p "$MZML"
  for f in "$RAW"/*.CDF; do
    stem=$(basename "$f" .CDF)
    [ -s "$MZML/$stem.mzML" ] || $PY bench/gc/cdf_to_mzml.py "$f" "$MZML/$stem.mzML" --as-is --floor \
      --min-mz $([ $v = ge85 ] && echo 85 || echo 0)
  done
  rm -rf "$RES/$v"
  $PY -m peak3d process --input "$MZML" --output "$RES/$v" --cores "$CORES" --mode gc --ri-ladder fame \
    --ri-carbons "$CARBONS" --no-report 2>&1 | grep -E "gc|retention|ladder|done" | tail -12
done
