# ReChorus-SimRec-ADG

机器学习期末大作业（第 15 小组）代码与实验报告仓库：**基于 ReChorus 1.0 的 *Graph-less Collaborative Filtering*（SimRec, WWW 2023）核心模型与主实验复现及改进方法 `SimRecADG v2` 扩展实验**。

- **小组编号**：15
- **小组成员**：黄浩明（24334051）、黄文韬（24334058）
- **复现论文**：Lianghao Xia, Chao Huang, Jiao Shi, and Yong Xu. *Graph-less Collaborative Filtering*. WWW 2023.
- **基础框架**：ReChorus 1.0（固定提交 `47fead107164f84d0838d6a2c2cf8749854e5091`）
- **课程报告**：[`复现工作区/ReChorus_SimRec/课程报告-第15组-黄浩明-黄文韬.pdf`](复现工作区/ReChorus_SimRec/课程报告-第15组-黄浩明-黄文韬.pdf)（LaTeX 源码：[`课程报告-第15组-黄浩明-黄文韬.tex`](复现工作区/ReChorus_SimRec/课程报告-第15组-黄浩明-黄文韬.tex)；Markdown 源稿：[`课程报告.md`](复现工作区/ReChorus_SimRec/课程报告.md)）

![SimRec 与 SimRecADG v2 框架总览](复现工作区/ReChorus_SimRec/reports/final_figures/fig1_architecture.png)

## 1. 主要复现与改进结果

### 1.1 原三数据集（全候选多正例协议，测试集 NDCG@20）

| 数据集 | 原论文 Table 2 | 自训教师 SimRec（n=5） | 作者教师对照（n=3） | SimRecADG v2（n=3） |
|---|---:|---:|---:|---:|
| Gowalla | 0.1592 | 0.1597±0.0003 | — | **0.1600±0.0005** |
| Yelp | 0.0414 | 0.0394±0.0004 | **0.0409±0.0001** | 0.0392±0.0002 |
| Amazon | 0.0734 | 0.0712±0.0002 | 0.0734±0.0002 | **0.0871±0.0001** |

### 1.2 `SimRecADG v2` 五数据集 3 种子对比（seed 42–44）

| 数据集 | 指标 | 原版 SimRec | SimRecADG v2 | 相对变化 |
|---|---|---:|---:|---:|
| Grocery | HR@20 / NDCG@20 | 0.6026±0.0014 / 0.3195±0.0013 | **0.6040±0.0017 / 0.3198±0.0012** | +0.24% / +0.10% |
| ml-1m | HR@20 / NDCG@20 | 0.8396±0.0017 / 0.4469±0.0012 | **0.8403±0.0017 / 0.4487±0.0012** | +0.08% / **+0.40%** |
| Gowalla | Recall@20 / NDCG@20 | 0.2447±0.0001 / 0.1598±0.0004 | **0.2459±0.0010 / 0.1600±0.0005** | +0.50% / +0.10% |
| Yelp | Recall@20 / NDCG@20 | 0.0787±0.0003 / 0.0394±0.0002 | 0.0786±0.0004 / 0.0392±0.0002 | -0.19% / -0.51% |
| Amazon | Recall@20 / NDCG@20 | 0.1044±0.0003 / 0.0713±0.0001 | **0.1215±0.0001 / 0.0871±0.0001** | **+16.35% / +22.06%** |

全部正式训练合计 **395 项**（主队列 366/366 + `SimRecADG` 队列 29/29），均通过 SHA256 与轮次审计，详见 `复现工作区/ReChorus_SimRec/reports/finished_runs_verification.json` 与 `adg_v2_summary.json`。

## 2. 目录结构

```text
.
├── README.md                          # 本说明文件
├── DATA_MANIFEST.json                 # 15 个数据文件的相对路径与 SHA256（不含原始数据）
├── 复现工作区/
│   ├── ReChorus_SimRec/               # 主项目目录（ReChorus 1.0 适配、实验与报告）
│   │   ├── src/                       # SimRec / SimRecADG / MatrixReader / MatrixRunner / 14 基线适配器
│   │   ├── adg_queue/                 # SimRecADG v2 独立队列计划与控制脚本
│   │   ├── reports/                   # 汇总 JSON/CSV、校验记录与 final_figures/ (fig1–fig8, html/pptx)
│   │   ├── generate_report_figures.py # fig2–fig8 生成脚本（支持快照独立运行）
│   │   ├── build_fig1_pptx.py         # fig1 原生可编辑单页 PPTX 生成脚本
│   │   ├── verify_simrec.py           # SimRec 双精度数值核对脚本
│   │   ├── verify_simrec_adg.py       # SimRecADG 退化一致性与梯度核对脚本
│   │   └── 课程报告.md / .tex / .pdf   # 最终课程报告及原生 XeLaTeX 源码
│   └── SimRec/methods/SimRec/         # 原论文参考实现源码
├── 复现实验/                          # 14 种原论文基线算法核心实现
├── 复现指导书/工具/                    # 原实验预设与论文对比工具
├── 复现准备/                          # 数据集划分与指标口径核对记录
└── 阅读材料/对照方法代码/              # 14 个对照方法的固定版本参考源码（保留原有 LICENSE）
```

> 仓库仅包含源代码、汇总结果、图表与报告，不含原始数据集、模型权重（`runs/`）、预训练教师权重、锁文件或运行日志。

## 3. 环境配置与数据准备

目标环境：Windows（已完整验证，后台队列调度与 NCL 聚类依赖 Windows API），Python 3.10，PyTorch 2.5.1+cu121（核心模型、数值核对与绘图脚本兼容标准 PyTorch 环境；依赖见 `复现工作区/ReChorus_SimRec/requirements.txt`）。

```powershell
py -3.10 -m venv .venvs/simrec310
& .venvs/simrec310/Scripts/python.exe -m pip install -r 复现工作区/ReChorus_SimRec/requirements.txt
```

按 `DATA_MANIFEST.json` 中 15 个文件的相对路径放入对应数据并核对 SHA256：
- 原作者三数据集（Gowalla、Yelp、Amazon）：`复现工作区/SimRec/Datasets/sparse_<dataset>/{trnMat,valMat,tstMat}.pkl`
- ReChorus 内置两数据集（Grocery_and_Gourmet_Food、ml-1m）：`复现工作区/ReChorus_SimRec/data/<dataset>/{train,dev,test}.csv`

## 4. 常用核对与复现命令

```powershell
Set-Location 复现工作区/ReChorus_SimRec

# 1. SimRec 与原实现双精度数值核对
& ../../.venvs/simrec310/Scripts/python.exe verify_simrec.py

# 2. SimRecADG v2 退化一致性与梯度核对
& ../../.venvs/simrec310/Scripts/python.exe verify_simrec_adg.py

# 3. 14 种原论文基线适配器核对
& ../../.venvs/simrec310/Scripts/python.exe verify_paper_baselines.py

# 4. 为新机器独立生成 384 项核心复现计划模板（无需预先存在旧 实验计划.json；注：实际执行的 366 项主队列与该早期模板差异见 reports/summary_results.json）
& ../../.venvs/simrec310/Scripts/python.exe generate_core_plan.py --relocate-existing-paths --output 实验计划.json

# 5. 重新生成报告图表与可编辑单页 PPTX（无原始 runs/ 时自动读取 reports/figure_data_snapshot.json）
& ../../.venvs/simrec310/Scripts/python.exe generate_report_figures.py
& ../../.venvs/simrec310/Scripts/python.exe build_fig1_pptx.py
```

## 5. 最小端到端复跑命令（从数据到指标）

完成第 3 节环境与数据准备后，可在 `复现工作区/ReChorus_SimRec` 下按以下两步复跑单种子教师与 `SimRecADG v2`（`--surpass_beta > 0` 会自动读取 `<teacher_path>.results.json`；若仅提供权重文件，请显式传入 `--teacher_val_score <float>`）：

```powershell
# 第 1 步：训练冻结图教师（以 Gowalla 为例；Amazon 同理改 --dataset amazon 与对应正则）
& ../../.venvs/simrec310/Scripts/python.exe src/matrix_main.py `
  --model_name MatrixSimRecTeacher --dataset gowalla --path ../SimRec/Datasets `
  --emb_size 32 --n_layers 4 --epoch 100 --lr 0.001 --reg 1e-7 --random_seed 42 `
  --model_path runs/demo_teacher_gowalla_s42/best.pt

# 第 2 步：训练定稿版 SimRecADG v2（全部五套数据集统一超参，含 smooth_kappa=2.0）
& ../../.venvs/simrec310/Scripts/python.exe src/matrix_main.py `
  --model_name MatrixSimRecADG --dataset gowalla --path ../SimRec/Datasets `
  --teacher_path runs/demo_teacher_gowalla_s42/best.pt --emb_size 32 --n_layers 4 --mlp_layers 1 `
  --epoch 100 --lr 0.001 --random_seed 42 `
  --surpass_beta 10.0 --l1_min_ratio 0.02 --l1_gate_min 1.0 `
  --frontier_ratio 0.3 --frontier_pool 16 --smooth_kappa 2.0 `
  --gated_mlp 0 --sphere_mode 0 --model_path runs/demo_adg_v2_gowalla_s42/best.pt
```

> 说明：为保留早期试点（`puregate`、`sphere_mode`、`gated_mlp`）的可追溯性，`SimRecADG.py` 保留了原始 CLI 默认参数；复现报告定稿的 `SimRecADG v2` 请务必显式传入上述参数。训练结束会在对应 `--model_path` 目录生成 `best.results.json`（含验证与测试全部指标）。

## 6. 小组分工

- **黄浩明（24334051）**：原论文精读与公式梳理、SimRec 与 `SimRecADG v2` 的 ReChorus 1.0 接入及数值核对、主复现前 3 个随机种子（seed 42–44）及改进队列执行与校验、课程报告撰写与仓库整理发布。
- **黄文韬（24334058）**：14 种原论文基线与 BUIR/DirectAU 适配及调优、主复现其余 2 个随机种子（seed 45–46）与九变体消融/作者教师对照执行、MAD/t-SNE 表示分析与 CUDA 推理计时、全部输出数据汇总及 8 张图表绘制与核查。
