#!/bin/bash
#SBATCH --job-name=rn-ext
#SBATCH --account=metabolomicsgrp
#SBATCH --partition=high
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --constraint=zen4
#SBATCH --array=0-6
#SBATCH --output=/quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29/logs/ext3-%A_%a.out
A=(LI2018 MX PR2464_ST004502 PR2464_ST004500 PR2464_ST004501 HZV029_full BM21_RP); cd /quobyte/metabolomicsgrp/fanzhou/hoffmann || exit 9
export PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=$TMPDIR/nc_$SLURM_ARRAY_TASK_ID
envs/peak3d/bin/python .worktrees/engine/bench/rownet/extract.py ${A[$SLURM_ARRAY_TASK_ID]} /quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29/data3
