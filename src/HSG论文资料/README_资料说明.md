# 论文资料包

**论文**：Slow gates need slow updates: timescale separation in hysteretic slow-state gated units
**作者**：刘晓静、孙文超、王松、陈方
**期刊**：Neurocomputing（已投稿，稿号 NEUCOM-D-26-28044）

---

## 目录

| 文件夹 | 内容 |
|---|---|
| `01_投稿文件/` | 可直接上传投稿系统的文件：正文、补充材料、投稿信、9 张图（PDF） |
| `02_源文件/` | Markdown 源文件，便于后续修改 |
| `03_图表/` | 9 张矢量图（PDF）+ 配色说明 |
| `04_投稿指南/` | 投稿清单、系统填写对照表、文献核验记录、一致性审计 |
| `05_代码/` | 全部实验脚本（数据未包含，见下） |

---

## 代码仓库

完整代码、数据与全部原始记录：
**https://github.com/No01379/hsg-slow-gates**（tag `v1.0`）

论文的 Data availability 声明的就是这个仓库。

---

## 关键数字速查

- 正文 16,759 词 · 42 条文献 · 9 图 10 表
- 主对照：锁存 0.850 vs MLP 0.473 / GLU 0.472 / LSTM 0.512（10 种子，Holm 校正 p ≤ 0.006）
- 设计方程：T_rec = K，Acc = 1 − K/B，K < B/2 有效
- 无标签场景：梯度 0.527 vs 门控 0.878（门控是唯一可行方案）
- 边界：十类任务被吸收（0.941 vs 0.942）；旋转/置换 MNIST 中性或有害

---

## 复现

见 `05_代码/` 中各脚本，或仓库 README。运行环境：Python 3.12 + PyTorch，纯 CPU 即可。
