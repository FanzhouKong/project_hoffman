#!/bin/bash
#SBATCH --job-name=rn-train
#SBATCH --account=metabolomicsgrp
#SBATCH --partition=high
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --constraint=zen4
#SBATCH --output=/quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29/logs/train-%A_%a.out
# sbatch --array=0-N train.sbatch FILE   (a line per job: KIND HOLDOUT SEED)
cd /quobyte/metabolomicsgrp/fanzhou/hoffmann || exit 9; export OMP_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1
envs/peaknet/bin/python .worktrees/engine/bench/rownet/train.py $(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$1")
