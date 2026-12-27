# 提交代码可移植性审计

2026-11-17接续：已用prepare_code_export.py导出本地阶段源码至复现工作区/课程提交准备/阶段代码_20261117，包含453份源码及依赖文件、15份数据SHA清单，不包含数据、模型、运行态或凭据。副本通过14基线CPU核对、四种复杂基线恢复、SimRec数学核对、合成矩阵接口及完整384项计划生成，来源文件SHA逐项匹配。记录见reports/code_export_verification_20261117.json。使用现有Python依赖环境检查，尚未从全新环境安装依赖，亦未发布或形成最终作业压缩包。下文保留初始审计发现与交付边界。

审计日期：2026-11-15。仅检查文件、依赖和本地 Git 状态，未修改训练源码、运行计划、控制或状态，未使用 GPU，未初始化仓库或发布文件。本审计不代表已经在干净环境完成全量复跑。

当前代码能够在本工作区运行，但只上传 `复现工作区/ReChorus_SimRec` 一个文件夹不足以复跑全部14种论文基线。最小提交方案是保留现有工作区相对目录结构，在提交副本中补齐依赖、可重新定位的计划和入口说明，无须改动正在训练的算法。

## 必须保留的目录边界

| 路径（相对于工作区根） | 用途 |
|---|---|
| `复现工作区/ReChorus_SimRec/src` | ReChorus Reader、Model、Dataset、Runner与本次算法适配 |
| `复现工作区/ReChorus_SimRec` 的控制、计划生成、汇总、验证和分析脚本 | 队列与结果复核；保留必要README、方案、依赖、LICENSE和最终报告 |
| `复现实验/additional_baselines.py`、`graph_baselines.py`、`autoencoder_baselines.py`、`disentangled_baseline.py`、`stacked_baseline.py`、`walk_baseline.py`、`baseline_numerics.py`、`routing_numerics.py`、`baseline_models.py` | `paper_baseline_loader.py`按相对路径加载的9个算法核心文件；当前ReChorus仍负责训练和评价 |
| `复现实验/faiss_cluster.py` | NCL隔离CPU聚类子进程，训练时实际调用 |
| `阅读材料/对照方法代码` 中已引用的源码和配置 | `baseline_models.py`在模块加载阶段提取类/函数，并对各方法的来源文件计算哈希 |
| `复现指导书/工具/run_experiment.py`、`复现实验/生成实验计划.py` | `generate_core_plan.py`以AST读取PRESETS、VARIANTS、BASELINES字面量，生成完整45天任务 |
| `复现工作区/SimRec/methods/SimRec` | 算法数学与矩阵评价核对需要此处Model、DataHandler、Params、StableOps、Main及Utils；正式训练不调用旧Coach |
| `复现工作区/SimRec/Datasets/sparse_{gowalla,yelp,amazon}` | 原三数据的固定九份矩阵，可独立提供下载和校验说明 |
| `复现工作区/ReChorus_SimRec/data/{Grocery_and_Gourmet_Food,ml-1m}` | 两补充数据的固定train/dev/test CSV，必须保留99负例列表 |

原14方法的来源文件覆盖：RecBole辅助函数、SGL-Torch、HCCF、NCL、LightGCN-PyTorch、NCF-author、NGCF-author、LR-GCCF-author、AutoRec-author、GCMC-author、DGCF-author、STAR-GCN-author、SELFRec-framework和DGL-PinSage-reference。保留源码取得时的README、已有LICENSE、提交号和本地来源JSON。可以依据`baseline_models.py`的`extract(...)`与`sources`并集精确收集所需文件；不能只收集当前选中算法的文件，因为模块加载时会先提取多个方法的定义。

## 已确认需修正的交付项

1. `requirements.txt`目前仅列Torch、NumPy、SciPy、tqdm和Pandas，缺少NCL必需的`faiss-cpu`，以及表示分析所需的Matplotlib和scikit-learn。当前环境实装版本分别为`faiss-cpu==1.9.0.post1`、`matplotlib==3.9.4`、`scikit-learn==1.5.2`。这些版本来自本地包元数据；未要求安装未使用的Seaborn或PyYAML。
2. 当前`实验计划.json`包含本机绝对`--path`和`--teacher_path`。新任务由生成器按新目录生成时能重定位，但生成器刻意原样保留首24项，这部分仍会保留旧机器教师路径。提交时应生成单独的可重新定位计划，重写已知路径参数到提交根或相对路径；原始运行配置、日志和材料哈希继续原样保留作为历史证据，不覆盖它们。
3. 当前README未明确说明需要工作区外层目录。应增加上表的仓库边界、从仓库根创建`.venvs/simrec310`并安装完整依赖的命令，以及进入`复现工作区/ReChorus_SimRec/src`执行原生入口的最小示例。根README目前仍把旧框架报告作为主要入口，应将当前ReChorus入口与旧框架已暂停的状态写清。
4. 队列层`queue_runtime.py`直接依赖`msvcrt`、Windows进程API和Windows虚拟环境目录，控制器调用PowerShell、`schtasks.exe`。NCL聚类子进程也使用Windows的`CREATE_NO_WINDOW`。可将当前可运行目标明确为Windows/Python3.10/NVIDIA环境；Linux运行尚未验证，不应承诺无修改跨平台。无需为本次Windows提交额外重构平台层。
5. 当前`.gitignore`未排除`runs`、大型检查点、数据缓存和历史归档。正式建仓前应明确代码、数据获取说明、最终汇总与图表的收录规则，排除虚拟环境、`.cache`、`__pycache__`、临时锁/PID、旧框架运行产物和调试模型。最佳模型如另行提供，列文件名、SHA和取得方式。

根目录三个ReChorus `.cmd`入口使用`%~dp0`相对定位，可随工作区根移动；前提是在相同相对位置创建`.venvs/simrec310`。桌面快捷方式属于本机便捷入口，不作为代码仓库必需文件。

## 数据重新取得的依据

原SimRec固定源码提交为`0b0f66ba8b64cf5e8d2ae3fd509df50438ede411`，官方仓库地址、九份矩阵规模及SHA记录见`复现准备/数据与评价代码核对记录.md`和`数据与评价核对结果.json`。本地官方目录含九份原矩阵，当前训练使用工作副本的相同固定划分。

两补充数据来自ReChorus1.0固定提交`47fead107164f84d0838d6a2c2cf8749854e5091`。其数据README提供Amazon Grocery 5-core和MovieLens来源，并有预处理notebook；重新从原始数据预处理不一定得到相同负例。最终README宜给出取得固定版本CSV的具体命令与SHA，保持既有划分与99负例，而非要求验收者自行重新随机切分。

## 本地仓库与验证状态

工作区根、`复现工作区/ReChorus_SimRec`及`复现工作区/SimRec`当前均不是Git工作树，因此这些位置尚无可用提交仓库或remote。`阅读材料/SimRec官方代码`和`rechorus1_tmp`是独立来源Git工作树，均有名为`origin`的remote，不能视作本次提交代码已上传。

Git与GitHub CLI已安装，`gh --version`返回2.101.0。本次未查询或更改认证、未联网发布。最终仍需建立本次代码仓库、完成可移植副本检查、发布到GitHub/Gitee，并把真实仓库链接写入报告；成员、小组编号及真实分工齐备后再生成要求命名的压缩包。
