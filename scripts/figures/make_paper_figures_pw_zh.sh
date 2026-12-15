#!/bin/bash
# 平面波路线的论文图(**中文版**)一键生成 -> paper_pw/figs_zh/*.pdf
#
# = make_paper_figures_pw.sh 的中文版: 数据、版式和图清单一样, 只是给六个图
#   脚本加上 --lang zh(图内文字换成中文; 数学符号与高对称点不变)。
#   注意: paper_pw/main_zh.tex 的图号与英文版不同(见下, 核实自 main_zh.aux)。
# 英文版(paper_pw/figs/)**不受影响**, 仍然由 make_paper_figures_pw.sh 生成。
#
# 两个数据源:
#   DATA   = 平面波路线的 TaS2/NbSe2 算例(默认 F:/tmp/tas2_pw500, @500)
#   DEFECT = 缺陷超胞的本地数据(仓库 .fsdata/); 服务器端见 make_defect_pw.sh
#
# 图的清单(与 paper_pw/main_zh.tex 的图号对应 —— 最终 6 图; 核实自 main_zh.aux 的 \newlabel):
#   fig1_bands      图 1  展开能带(原胞 + 两个超胞, 折叠图像)
#   fig4_verify     图 2  验证: TaS2/NbSe2 各三个面板(背景场 + 费米面)
#   fig2_covariance 图 3  协变性: A(k,E_F)(单面板; 逐操作 δ(R) 在 Table III)
#   fig5_ridge      图 4  脊顶 vs 等值线
#   fig6_velocity   图 5  费米速度
#   fig7_cdw39      图 6  CDW 态的展开谱
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
# @500 重算的数据目录(ENCUT=500, TaS2/NbSe2 均 96x96); @400 旧数据保留在
# F:/tmp/tas2_pw/ 供溯源对比, 不再用于出图。
DATA="${DATA:-F:/tmp/tas2_pw500}"
DEFECT="${DEFECT:-$HERE/../../.fsdata}"
OUT="${OUT:-$HERE/../../paper_pw/figs_zh}"
export PYTHONIOENCODING=utf-8
mkdir -p "$OUT"
cd "$DATA"

# 面板标题: 数学部分仍用 mathtext($...$), 中文部分直接写汉字。
# 中文与拉丁/公式之间**不留空格**(中文排版惯例)。
TAS_TITLE='原胞（直接计算）,$3\times1\times1$超胞,$\sqrt{3}\times\sqrt{3}$超胞'

# --------------------------------------------------------------- 图 1 展开能带
# **折叠图像**(`--color-by folded` 是画法): 数据是 `--unfold-mode full` 的 .dat
# (96 条超胞带, 每条只画一次, 颜色 = 它在**匹配候选**上的权重)。
# 实测(1T-TaS2, 3x1x1 band path, @500): 95.3% 的态主导度 >0.99(几乎唯一属于
# 一个候选)⇒ 主带(w≈1), 就是原胞的带; 约 1.5% 的态被两个候选平分(w≈0.5)。
# 属于其它候选的态在匹配候选上 w≈0 ⇒ 真实权重不可见, 故用约定的固定小值
# (0.11)画成暗蓝细线(折叠副本)。**不能**用 `--unfold-mode fold`: 它把同一
# 能量在每个候选通道各画一次, 三者完全重合, 只会把图叠成过饱和的亮块。
# 数据来自服务器上 `--unfold-mode full` 的展开(unfoldfs_e2e_ta/bandfs96_*)。
# --ef = @500 原胞直算的 DOSCAR 费米能(-1.501418; @400 时是 -1.501119)。
python "$HERE/paper_fig_bands.py" --ef -1.501418 \
  --prim-dat tas2_prim.dat --unfold tas2_full_sc_pw.dat,tas2_full_scsqrt3_pw.dat \
  --titles "$TAS_TITLE" --labels '$\Gamma$:0,M:1.0781,K:1.7005,$\Gamma$:2.9453' \
  --out "$OUT/fig1_bands.pdf" --png "$OUT/fig1_bands.png" \
  --e-min -4.2 --e-max 1.0 --sigma 0.05 --color-by folded \
  --height 3.9 --lang zh

# --------------------------------------------------------------- 图 3 协变性
python "$HERE/paper_fig_pw_covariance.py" \
  --npz tas2_fs96_sc3x1x1_pw.npz --prim PRIMCELL.vasp \
  --supercell "$HERE/../../.fsdata/TaS2_sc3x1x1_POSCAR" \
  --direct-npz tas2_fs96_prim_pwref.npz --panels a --height 2.6 \
  --out "$OUT/fig2_covariance.pdf" --png "$OUT/fig2_covariance.png" \
  --lang zh

# --------------------------------------------------------------- 图 2 验证协议
python "$HERE/paper_fig_fs_field.py" \
  --tas2-prim PRIMCELL.vasp \
  --tas2-npz tas2_fs96_prim_pwref.npz,tas2_fs96_sc3x1x1_pw.npz,tas2_fs96_scsqrt3_pw.npz \
  --nbse2-prim NbSe2_prim.vasp \
  --nbse2-npz nbse2/nbse2_fs96_prim_pwref.npz,nbse2/nbse2_fs96_sc3x1x1_pw.npz,nbse2/nbse2_fs96_scsqrt3_pw.npz \
  --out "$OUT/fig4_verify.pdf" --png "$OUT/fig4_verify.png" \
  --lang zh

# --------------------------------------------------------------- 图 4 脊顶
python "$HERE/paper_fig_ridge.py" --npz nbse2/nbse2_fs96_prim_pwref.npz \
  --prim NbSe2_prim.vasp \
  --out "$OUT/fig5_ridge.pdf" --png "$OUT/fig5_ridge.png" \
  --lang zh

# --------------------------------------------------------------- 图 5 费米速度
python "$HERE/paper_fig_vf.py" --npz-prim nbse2/nbse2_fs96_prim_pwref.npz \
  --npz-unf nbse2/nbse2_fs96_sc3x1x1_pw.npz \
  --out "$OUT/fig6_velocity.pdf" --png "$OUT/fig6_velocity.png" --height 2.6 \
  --lang zh

# --------------------------------------------------------------- 图 6 CDW 展开谱
python "$HERE/paper_fig_cdw.py" --ef 5.389338 \
  --assign tas2_cdw39_pw.dat --full tas2_cdw39_pw_full.dat \
  --width 3.4 --height 2.4 --sigma 0.06 --e-min -3.0 --e-max 1.5 \
  --labels '$\Gamma$:0,M:1.0805,K:1.7043,$\Gamma$:2.9520,A:3.4785,L:4.5590,H:5.1829,A:6.4305' \
  --out "$OUT/fig7_cdw39.pdf" --png "$OUT/fig7_cdw39.png" \
  --lang zh

# --------------------------------------------------------------- 缺陷超胞(已从论文移除)
# 缺陷超胞的图已随缺陷一节从论文中移除(24x24 网格给出的费米面不够
# 光滑),故不再出图; 脚本仍在 scripts/figures/paper_fig_defect.py。


echo "=== 论文图(平面波路线, 中文版) ==="; ls -la "$OUT"/*.pdf
