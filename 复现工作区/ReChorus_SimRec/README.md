# SimRec on ReChorus1.0

本项目正在将 Graph-less Collaborative Filtering 的完整算法和指导书实验迁入 ReChorus1.0。早期8项任务是简化版本的试运行，已归档至 archive/20261114_simplified。当前进展、算法修正和剩余范围见 [整改与剩余计划](整改与剩余计划.md)。课程报告仍是草稿。

用户提出一个半月期限后，采用[45天核心方案](45天核心方案.md)，保留五数据集、原十四基线、新增两算法、多种子和九种消融，缩减密集搜索与重复容量研究，预算400–450GPU小时。

ReChorus 官方分支提交为 47fead107164f84d0838d6a2c2cf8749854e5091。两套补充数据为框架内置 Grocery_and_Gourmet_Food 与 ml-1m；Gowalla、Yelp、Amazon 保留作者原矩阵划分，由本项目 MatrixReader 读取。

## 运行和暂停

桌面有 ReChorus 的暂停复现、继续复现、查看进度三个入口。继续入口在后台顺序执行实验计划.json，已完成任务跳过，未完成任务读取最近完整轮的模型、Adam和随机状态。暂停入口等待后台训练退出并显示确认，确认后可以关机。查看进度会显示当前完整轮断点。电脑关机或睡眠期间不进行本地GPU训练，开机后使用继续入口。

Codex 检查频率按用户要求设置为每5小时。它读取当前聊天、整改与剩余计划、实验计划与日志，核对失败并接续后续实验。状态中的 batch_completed 表示本批已安排任务结束。

## 代码和输出

| 路径 | 内容 |
|---|---|
| src/main.py | ReChorus 原生训练与评价入口 |
| src/matrix_main.py | 原矩阵数据的ReChorus入口，使用GeneralModel、Dataset和Runner生命周期 |
| src/helpers/MatrixReader.py、MatrixRunner.py | 编号偏移、完整候选多正例Recall/NDCG评价和分块计算 |
| src/models/general/SimRec.py | 学生、逐节点自适应损失与教师 |
| src/models/general/SimRecTeacher.py | 教师的原生入口 |
| src/utils/simrec_losses.py | 原全候选损失的分块计算 |
| src/models/general/PaperBaseline.py | 原14种对照的ReChorus模型接口和原算法核心 |
| generate_core_plan.py、实验计划.json | 387个实验归属，复用后384个训练任务，含依赖与验证集选参规则 |
| analyze_native.py | 正式检查点的MAD、t-SNE/KDE与同步GPU推理计时，CUDA计时要求暂停队列 |
| runs/任务名 | 该任务独立日志、最佳模型、最近完整断点与最终JSON |
| reports | 数学核对、续跑核对和实际结果汇总 |
| verify_finished_runs.py | 已完成正式任务的轮数、最佳轮、结果/材料SHA及Adam/RNG增量审计；只写一份审计报告 |
| compare_native_paper.py | 原三数据主模型与指导书转录的Table 2数值对照，区分五种子完成和部分结果 |
| archive | 简化版本源码、计划和结果快照 |

当前使用 Python3.10.11、PyTorch2.5.1+cu121、NumPy1.26.4、SciPy1.13.1、Pandas2.2.3 和 tqdm4.51.0。模型通过 GeneralModel 接入框架，教师和学生均按验证 NDCG@20 选择最佳检查点，最终单独测试。补充数据采用框架99负例HR/NDCG@5/10/20/50；原三数据采用完整候选多正例Recall/NDCG@20/40，只屏蔽训练交互，保留原划分中的冷用户。原数据每三轮实际验证并在末轮验证，日志明确标记复用验证值的轮次。

## 核对

在项目根目录执行 verify_simrec.py 会与原已核对工作区比较小图损失和学生梯度。完整模型及四种消融的float64检查通过。两轮训练再恢复第三轮与连续三轮训练的参数误差低于1e-6，随机状态一致。后续正式实验仍需以完整数据和固定配置完成。

定期可执行 `python verify_finished_runs.py`，读取已完成任务并写reports/finished_runs_verification.json。原生矩阵任务要求全部材料哈希匹配；首24项完成后main.py的已知来源补记及缺Reader/派生Runner的历史记录单列警告，不改写原证据。每次重查结果、历史、模型和来源SHA；仅未变的最近完整断点复用Adam/RNG审计，读取新断点时映射到CPU。真正的校验失败返回非零，不修改训练队列。

审计、collect_results.py及update_progress.py通过后，可执行 `python compare_native_paper.py`，生成reports/native_paper_comparison.json/csv/md。论文数值来自指导书19.1和配套compare_paper.py已有转录，保留源文件SHA；不执行旧框架训练。不同配置组独立比较，恰好42–46五种子才标为该组完成。结果用于描述差异，不作为显著性检验或全作业完成证明。

2026-11-15首批24项已完成100轮全数据训练并核验，原三数据正式任务接续运行。14种论文对照已通过CPU损失、梯度、ID评分与保存重载检查，DGCF、STAR-GCN、SLRec、PinSage还通过Adam和全局/私有随机状态续跑核对。STAR为隐式BPR适配，SLRec/PinSage为ID框架参考适配，具体来源写入每次配置；这些差异在最终报告说明。

生成候选训练计划可执行 `python generate_core_plan.py`，默认写reports/core_plan_candidate.json，不改控制或状态。当前完整队列已安装，重建前先核对现有运行记录。四种核心基线先比较三个seed42候选，仅用验证NDCG@20选择，再以胜出配置执行43、44种子，测试不参与选参。课程报告、表示与效率分析、代码仓库发布、成员分工和提交压缩包仍待完成，详见计划remaining_analysis_and_delivery及[阶段进度](reports/阶段进度.md)。

2026-11-17原三数据教师及学生seed42、43、44均已完成，累计36项，seed45、46接续。三数据师生的十二张表示图和三组正式CUDA计时保存在reports/native_analysis；其他基线分析待正式检查点。未启动的可因子化模型采用65536物品评价分块，NeuMF保持8192；全部候选仍参与评价。已启动任务参数保留，后台CPU线程限制为2。相同全候选协议下，汇总允许不同评价批次/分块资源设置，逐次配置仍记录原值。

## 提交目录与换机运行

最终仓库需要保留工作区外层结构。原14基线还依赖外层复现实验中的9个算法核心文件、faiss_cluster.py，以及阅读材料/对照方法代码中的固定来源源码；计划预设来自复现指导书/工具/run_experiment.py及复现实验/生成实验计划.py。具体清单见reports/submission_portability_audit.md，单独复制本文件夹无法运行全部对照。

当前运行目标为Windows、Python3.10与NVIDIA GPU。在仓库根创建 `.venvs/simrec310`，安装本目录requirements.txt；NCL需要Faiss，表示分析需要Matplotlib和scikit-learn，均已列明版本。固定三套矩阵放在复现工作区/SimRec/Datasets，框架两套CSV放在本目录data，保留原划分和99负例。

换机重新运行时，可用 `python generate_core_plan.py --relocate-existing-paths --output 实验计划.json` 生成指向新工作区的训练计划。此命令为新的运行准备路径，原始结果、配置和SHA记录保留原样；不要把本机实验状态复制为新机器的完成证明。当前仓库发布与最终提交包尚未完成。
