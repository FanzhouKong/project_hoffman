#!/bin/bash
#SBATCH --job-name=rn-bench
#SBATCH --account=metabolomicsgrp
#SBATCH --partition=high
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --constraint=zen4
#SBATCH --array=0-23
#SBATCH --output=/quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29/logs/bench-%A_%a.out
# 1.5.4 + the network on the picks of 1.5.4 (results/peak3d_TAbase); a study the network learned from gets the weights made without it (D/weights/RUN.npz)
R=/quobyte/metabolomicsgrp/fanzhou/hoffmann; S=/quobyte/metabolomicsgrp/fanzhou/hoffmann/results/rownet_2026-12-29; cd $R || exit 9
run=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $R/results/noise_rules_2026-12-29/runs.txt); Y=(); PY=$R/envs/peak3d/bin/python; M=$R/results/peak3d_TAbase/$run/peak3d_out
W=$(mktemp -d "$TMPDIR/rn_${run}_XXXX"); cp -r $R/results/noise_rules_2026-12-29/ws/$run/cache $W/cache; cp -r $S/code $W/code; [ -f $S/weights/$run.npz ] && cp $S/weights/$run.npz $W/code/peak3d/rownet.npz
if [ $run = MX ]; then PY=$R/envs/asteroid_test/bin/python; Y=(--compounds); M=$R/results/time_agreement_2026-12-29/mx/TAbase; fi
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$W/mpl; cd $W
for v in ${V:-RN}; do n=$v; mkdir $n; cp -r $M/features $n/; cp $M/params.json $n/; [ -d $M/ms2 ] && cp -r $M/ms2 $n/; c=$W/code; [ $v = base ] && c=$R/results/time_agreement_2026-12-29/code_base
PYTHONPATH=$c NUMBA_CACHE_DIR=$W/nc_$v /usr/bin/time -v -o time_$n.txt $PY -m peak3d align --output $n --cores 32 --cache-dir $W/cache "${Y[@]}" > $n.log 2>&1 || { echo "FAILED $n"; tail -8 $n.log; exit 1; }
echo "$run $n $(grep -E 'Elapsed|Maximum' time_$n.txt | sed 's/.*: //' | tr '\n' ' ') $(grep -o 'gap-filled.*' $n.log | grep -o '([0-9.]* s)') $(grep 'background ions' $n.log)"; done
cmp $M/aligned_feature_table.tsv RN/aligned_feature_table.tsv > /dev/null && echo "$run identical to 1.5.4"
o=$R/results/peak3d_${OUT:?set OUT}/$run; [ $run = MX ] && o=$S/mx_${OUT:?set OUT}; mkdir -p $o; rm -rf $o/peak3d_out; cp -r RN $o/peak3d_out && cp time_RN.txt $o/time.txt && cp RN.log $o/tool.log && date > $o/DONE; echo "$run done $SECONDS s"
