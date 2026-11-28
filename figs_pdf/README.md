# 投稿用矢量图（PDF，300 dpi 等效，字体嵌入 Type 42）

文件名与正文图片路径一一对应（`../out/<name>.png`）。

| 文件 | 正文 | 内容 |
|---|---|---|
| fig_schematic.pdf | Figure 1 | 单元结构：快通路、门控、两个状态变体 |
| fig1_2cycle.pdf | Figure 2 | 漏积分 2-周期（3 种子均值 ± sd） |
| phase_full.pdf | Figure 3 | 门控更新周期相图 + 恢复曲线 |
| k_law5.pdf | Figure 4 | 设计方程（5 种子误差棒） |
| fig7_traces.pdf | Figure 5 | 块内恢复轨迹（K=5 / K=20） |
| fig9_noise.pdf | Figure 6 | 奖励噪声下的两种门控 |
| fig4_loss.pdf | Figure 7 | 三种条件的损失曲线 |
| fig_baselines.pdf | Figure 8 | 主对照柱状（10 种子 95% CI） |
| fig8_absorption.pdf | Figure 9 | 吸收 vs 崩塌 |

统一配色：本方法 `#1f6feb`（蓝）、失效/漏积分 `#d1453b`（红）、中性基线 `#8b949e`（灰）、次要序列 `#d29922`（琥珀）、正向 `#2f9e44`（绿）。

生成脚本：`../make_figs_final.py`。
