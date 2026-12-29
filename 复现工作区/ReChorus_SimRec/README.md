# SimRec 与 SimRecADG v2 on ReChorus 1.0

本目录为课程期末大作业主项目：在 ReChorus 1.0（固定提交 `47fead107164f84d0838d6a2c2cf8749854e5091`）下完成 *Graph-less Collaborative Filtering*（SimRec, WWW 2023）的核心模型与主实验复现，并开展对照与改进方法 `SimRecADG v2` 的扩展实验。

全部正式训练合计 **395 项**（主队列 366/366 + `SimRecADG` 队列 29/29），均已完成 100 轮训练并通过 SHA256 与轮次审计，汇总见 `reports/summary_results.json`、`reports/finished_runs_verification.json` 与 `reports/adg_v2_summary.json`。

## 1. 数据集与评估协议

- **原作者三数据集**（Gowalla、Yelp、Amazon）：由 `MatrixReader` 与 `MatrixRunner` 接入，保留原作者矩阵划分与冷用户，采用全候选多正例 Recall/NDCG@20, 40（仅屏蔽训练交互）。
- **ReChorus 内置双数据集**（Grocery_and_Gourmet_Food、ml-1m）：由原生 `BaseReader` 与 `BaseRunner` 接入，保留自带 `train/dev/test` 划分与固定 99 负例，评价指标为 HR/NDCG@5, 10, 20, 50。

两类协议严格分开报告，不做跨协议混合比较。

## 2. 主要目录与脚本

| 路径 | 说明 |
|---|---|
| `src/main.py` | ReChorus 原生训练与评价入口（补充双数据集） |
| `src/matrix_main.py` | 原矩阵数据的 ReChorus 入口（`MatrixReader` / `MatrixRunner`） |
| `src/models/general/SimRec.py` | 原版 SimRec 学生、逐节点梯度自适应与图教师 `SimRecTeacher` |
| `src/models/general/SimRecADG.py` / `MatrixSimRecADG.py` | 改进方法 `SimRecADG v2`（超越教师放权、均匀用户边界蒸馏与平滑 `L3` 权重） |
| `src/models/general/PaperBaseline.py` | 14 种原论文基线算法的 ReChorus 接口适配器 |
| `src/utils/simrec_losses.py` | 全候选 InfoNCE、软标签 CE、UI/UU/II 对比正则分块实现 |
| `adg_queue/` | `SimRecADG v2` 独立队列计划与控制脚本 |
| `reports/` | 汇总 JSON/CSV、审计结果、`figure_data_snapshot.json` 与 `final_figures/` |
| `verify_simrec.py` | SimRec 与原作者实现双精度数值核对脚本 |
| `verify_simrec_adg.py` | SimRecADG 退化一致性、门控/衰减与梯度核对脚本 |
| `verify_paper_baselines.py` | 14 种原论文基线适配器核对脚本 |
| `generate_core_plan.py` | 生成可重定位路径的实验计划 |
| `generate_report_figures.py` | 生成 `fig2`–`fig8`（无原始 `runs/` 时自动回退至 `reports/figure_data_snapshot.json`） |
| `build_fig1_pptx.py` | 生成原生可编辑单页架构图 `reports/final_figures/fig1_architecture.pptx` |
| `课程报告.md` / `.tex` / `.pdf` | 最终课程报告源稿、原生 XeLaTeX 源码与 PDF 成品 |

## 3. `SimRecADG v2` 规范启动参数

`SimRecADG.py` 为保留早期试点（`puregate`、`sphere_mode`、`gated_mlp`）的可复现性而保留了原有 CLI 默认参数；论文/报告中定稿的 `SimRecADG v2` 统一使用以下参数（五数据集完全一致）：

```text
--surpass_beta 10.0 --l1_min_ratio 0.02 --l1_gate_min 1.0 \
--frontier_ratio 0.3 --frontier_pool 16 --smooth_kappa 2.0 \
--gated_mlp 0 --sphere_mode 0
```

## 4. 环境、核对与可移植性说明

- 目标环境：Windows（后台队列调度与 NCL 聚类子进程依赖 Windows API），Python 3.10，PyTorch 2.5.1+cu121，完整依赖见 `requirements.txt`。核心模型、数值核对与绘图脚本兼容标准 PyTorch 环境。
- 14 种原论文基线依赖仓库外层的 `复现实验/` 核心算法文件、`复现指导书/工具/` 预设以及 `阅读材料/对照方法代码/` 固定参考源码，请保留完整仓库目录结构。
- 首批 24 项补充数据运行保留了已记录的 `main.py` 溯源警告，其余全部正式运行均通过完整哈希校验，详见 `reports/finished_runs_verification.json`。
- 基线适配边界：STAR-GCN 采用隐式 BPR 统一维度适配，SLRec 为缺少元数据掩码的纯 ID 实现，PinSage 为参考 DGL 的 ID 游走适配。

常用校验命令（在仓库根创建 `.venvs/simrec310` 并安装 `requirements.txt` 后执行）：

```powershell
& ../../.venvs/simrec310/Scripts/python.exe verify_simrec.py
& ../../.venvs/simrec310/Scripts/python.exe verify_simrec_adg.py
& ../../.venvs/simrec310/Scripts/python.exe verify_paper_baselines.py
& ../../.venvs/simrec310/Scripts/python.exe generate_report_figures.py
& ../../.venvs/simrec310/Scripts/python.exe build_fig1_pptx.py
```

## 5. 最小端到端复跑流程（以 Gowalla 为例）

1. 按仓库根 `DATA_MANIFEST.json` 放置数据集并校验 SHA256。
2. 训练单种子冻结教师（生成 `runs/demo_teacher_gowalla_s42/best.pt` 及同名 `.results.json`）：

```powershell
& ../../.venvs/simrec310/Scripts/python.exe src/matrix_main.py `
  --model_name MatrixSimRecTeacher --dataset gowalla --path ../SimRec/Datasets `
  --emb_size 32 --n_layers 4 --epoch 100 --lr 0.001 --reg 1e-7 --random_seed 42 `
  --model_path runs/demo_teacher_gowalla_s42/best.pt
```

3. 运行原版 `SimRec` 或改进版 `SimRecADG v2`（`--surpass_beta > 0` 会自动读取 `<teacher_path>.results.json`；若仅提供权重文件，请显式传入 `--teacher_val_score <教师验证NDCG@20>`）：

```powershell
& ../../.venvs/simrec310/Scripts/python.exe src/matrix_main.py `
  --model_name MatrixSimRecADG --dataset gowalla --path ../SimRec/Datasets `
  --teacher_path runs/demo_teacher_gowalla_s42/best.pt --emb_size 32 --n_layers 4 --mlp_layers 1 `
  --epoch 100 --lr 0.001 --random_seed 42 --surpass_beta 10.0 --l1_min_ratio 0.02 `
  --l1_gate_min 1.0 --frontier_ratio 0.3 --frontier_pool 16 --smooth_kappa 2.0 `
  --gated_mlp 0 --sphere_mode 0 --model_path runs/demo_adg_v2_gowalla_s42/best.pt
```

无既有 `实验计划.json` 时，`generate_core_plan.py --relocate-existing-paths --output 实验计划.json` 亦可独立生成早期 384 项核心复现计划模板（注：实际完成的 366 项主队列与该模板存在增删，精确任务清单见 `reports/summary_results.json` 与 `adg_queue/adg_plan.json`）。
