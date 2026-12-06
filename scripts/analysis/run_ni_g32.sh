#!/bin/bash
# 等 32x32x32 Gamma 网格的两个 VASP 作业跑完 -> 反折叠 -> 把 npz 拉回本地。
# (登录节点只有 1 个核, 反折叠必须上计算节点。)
set -u
D=/data/wjlu/work/claude/mag_ni_g32
PY=/data/wjlu/program/anaconda3/bin/python3
export PYTHONPATH=$D/pkg
export PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

echo "=== 等待静态算例结束 ==="
for i in $(seq 1 360); do
  ok=1
  for j in prim sc; do
    grep -q "=== end" "$D/$j"/slurm_*.out 2>/dev/null || ok=0
  done
  [ $ok -eq 1 ] && { echo "ALL DONE $(date +%H:%M:%S)"; break; }
  sleep 20
done

echo "================= 反折叠 ================="
cd "$D/sc" || exit 1
ls -la WAVECAR EIGENVAL DOSCAR
$PY -m unfoldfs.cli unfold --dir . --wavecar WAVECAR --ef auto --sigma 0.06 \
    --outdir fs 2>&1 | tail -45
ls -la fs
echo "UNFOLD DONE $(date +%H:%M:%S)"
