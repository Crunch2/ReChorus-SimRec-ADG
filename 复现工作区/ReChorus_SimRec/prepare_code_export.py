"""Copy a reviewable source-only stage export; never alter live experiment files.

Run from this project with the existing Python interpreter:
  python prepare_code_export.py --output ../课程提交准备/阶段代码_20261117
The destination must be absent or empty. Data and trained models are excluded.
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[1]
PROJECT_RELATIVE = PROJECT.relative_to(WORKSPACE)
CORE_FILES = (
    'additional_baselines.py', 'graph_baselines.py', 'autoencoder_baselines.py',
    'disentangled_baseline.py', 'stacked_baseline.py', 'walk_baseline.py',
    'baseline_numerics.py', 'routing_numerics.py', 'baseline_models.py',
    'faiss_cluster.py', '生成实验计划.py',
)
VENDORS = (
    'AutoRec-author', 'DGCF-author', 'DGL-PinSage-reference', 'GCMC-author',
    'HCCF', 'LightGCN-PyTorch', 'LR-GCCF-author', 'NCF-author', 'NCL',
    'NGCF-author', 'RecBole-v1.0.0-辅助函数', 'SELFRec-framework', 'SGL-Torch',
    'STAR-GCN-author',
)
EXCLUDED_DIRS = {
    '.git', '.hg', '.svn', '.venv', 'venv', '.env', 'node_modules',
    '__pycache__', '.cache', '.ipynb_checkpoints', 'runs', 'logs', 'log',
    'datasets', 'dataset', 'data', 'checkpoints', 'pretrained', 'archive',
    'dist', 'build', '.idea', '.vscode',
}
SOURCE_SUFFIXES = {
    '.py', '.pyi', '.pyx', '.pxd', '.md', '.rst', '.txt', '.yaml', '.yml',
    '.json', '.toml', '.ini', '.cfg', '.conf', '.xml', '.properties',
    '.sh', '.ps1', '.bat', '.cmd', '.ipynb', '.c', '.cc', '.cpp', '.h',
    '.hpp', '.m', '.r', '.jl', '.scala', '.java', '.cmake',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def source_tree(folder):
    """Walk source trees without entering VCS, data, cache or run directories."""
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for current, directories, names in os.walk(folder, followlinks=False):
        directories[:] = sorted(name for name in directories
                                if name.lower() not in EXCLUDED_DIRS
                                and not (Path(current) / name).is_symlink())
        for name in sorted(names):
            path = Path(current) / name
            if path.is_symlink():
                continue
            lower = name.lower()
            if (path.suffix.lower() in SOURCE_SUFFIXES
                    or lower in {'license', 'licence', 'copying', 'notice', 'makefile', 'dockerfile'}
                    or lower.startswith(('license.', 'licence.', 'copying.', 'notice.'))):
                # Do not export common credential-bearing environment files.
                if lower not in {'.env', '.env.local', '.npmrc', '.pypirc'}:
                    yield path


def selected_files():
    files = set(source_tree(PROJECT / 'src'))
    files.update(path for path in PROJECT.iterdir()
                 if path.is_file() and not path.is_symlink()
                 and path.suffix.lower() in {'.py', '.ps1'})
    for name in ('LICENSE', 'README.md', 'requirements.txt', '45天核心方案.md', '.gitignore'):
        files.add(PROJECT / name)
    files.add(PROJECT / 'data/README.md')
    files.add(PROJECT / 'reports/submission_portability_audit.md')
    files.update(WORKSPACE / '复现实验' / name for name in CORE_FILES)
    files.add(WORKSPACE / '复现指导书/工具/run_experiment.py')
    files.add(WORKSPACE / '复现指导书/工具/compare_paper.py')
    files.update(source_tree(WORKSPACE / '复现工作区/SimRec/methods/SimRec'))
    for name in VENDORS:
        files.update(source_tree(WORKSPACE / '阅读材料/对照方法代码' / name))
    for name in ('README.md', 'LICENSE'):
        path = WORKSPACE / '复现工作区/SimRec' / name
        if path.is_file():
            files.add(path)
    # Keep local source records and existing licenses without copying papers/data.
    for name in ('资料来源与版本.json',):
        path = WORKSPACE / '阅读材料' / name
        if path.is_file():
            files.add(path)
    for name in ('数据与评价代码核对记录.md', '数据与评价核对结果.json'):
        files.add(WORKSPACE / '复现准备' / name)
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError('Missing regular source file: ' + str(path))
        path.resolve().relative_to(WORKSPACE)
    return sorted(files, key=lambda path: path.relative_to(WORKSPACE).as_posix())


def data_manifest():
    paths = [WORKSPACE / '复现工作区/SimRec/Datasets' / ('sparse_' + dataset) / name
             for dataset in ('gowalla', 'yelp', 'amazon')
             for name in ('trnMat.pkl', 'valMat.pkl', 'tstMat.pkl')]
    paths += [PROJECT / 'data' / dataset / (phase + '.csv')
              for dataset in ('Grocery_and_Gourmet_Food', 'ml-1m')
              for phase in ('train', 'dev', 'test')]
    return [{'path': path.relative_to(WORKSPACE).as_posix(),
             'sha256': sha256(path), 'bytes': path.stat().st_size, 'included': False}
            for path in paths]


def fresh_template(destination):
    original = json.loads((PROJECT / '实验计划.json').read_text(encoding='utf-8-sig'))
    tasks = []
    for source in original['tasks'][:24]:
        arguments = list(source['args'])
        if '--teacher_path' in arguments:
            index = arguments.index('--teacher_path') + 1
            teacher = arguments[index].replace('\\', '/').split('/')[-2]
            arguments[index] = str(destination / PROJECT_RELATIVE / 'runs' / teacher / 'best.pt')
        task = {'name': source['name'], 'args': arguments}
        if source.get('entry_point'):
            task['entry_point'] = source['entry_point']
        tasks.append(task)
    if len(tasks) != 24 or len({task['name'] for task in tasks}) != 24:
        raise ValueError('Expected the preserved first24 task template.')
    return {'version': 1, 'scope': 'Fresh first24 template only. Generate the complete384 plan before running.',
            'export_stage': True, 'tasks': tasks}


def readme():
    return '''# ReChorus SimRec 阶段源码包

本目录是用于核对和新机器复跑的阶段源码副本，尚非完整课程提交包。未包含训练数据、最佳模型、原始训练结果、实验状态、控制指令、缓存或个人凭据，未上传GitHub/Gitee。成员信息、最终报告和全部实验仍需另行完成。

保留外层相对目录是运行14种基线与数学核对的必要条件。正式训练使用复现工作区/ReChorus_SimRec；复现实验中的文件在此仅作为算法核心和参数来源，不启动旧框架队列。各vendor保留现有README与LICENSE，适配边界见45天方案及每次配置。

## Windows新环境

在源码包根目录使用PowerShell，Python3.10及NVIDIA GPU：

```powershell
py -3.10 -m venv .venvs/simrec310
& .venvs/simrec310/Scripts/python.exe -m pip install -r 复现工作区/ReChorus_SimRec/requirements.txt
Set-Location 复现工作区/ReChorus_SimRec
& ../../.venvs/simrec310/Scripts/python.exe generate_core_plan.py --relocate-existing-paths --output 实验计划.json
```

导出计划只是首24项无运行状态模板；上述生成命令应得到387个实验归属、384个训练任务。包再次移动后，应在移动后的目录重新执行生成命令，重新定位教师路径。原机器的完成记录不作为新机器运行状态。

五套固定数据须另行取得，按DATA_MANIFEST.json中15个文件的相对路径放置并逐项验证SHA256。原三数据使用作者固定划分，两个框架数据保留train/dev/test CSV及提供的99负例，不重新随机切分。来源见复现准备/数据与评价代码核对记录.md（内含固定SimRec仓库与提交号）和复现工作区/ReChorus_SimRec/data/README.md（框架数据来源）；ReChorus固定提交47fead107164f84d0838d6a2c2cf8749854e5091及项目来源见项目README。此导出器未联网重新验证下载可用性，未打包数据。

源码级CPU核对可以执行项目目录中的verify_simrec.py、verify_paper_baselines.py与verify_paper_resume.py；矩阵接口的合成检查为src/verify_matrix_integration.py，--actual-data要求先放好固定矩阵。Faiss仅用于NCL，分析使用Matplotlib/scikit-learn，均列于requirements。

数据就绪后，在项目目录通过ReChorus_控制.py resume启动新的后台队列，pause --user人工暂停，status查看状态。运行层目前面向Windows；控制入口可能安装本地守护计划任务，使用前阅读项目README与控制器源码。源码导出本身不启动训练或安装任务。

SOURCE_MANIFEST.json列出逐个复制文件的相对路径与SHA256，以及生成文件的SHA256。原始文件均由copy2复制后逐项比对，生成的计划和本README明确标记为导出产物，不伪装为历史训练证据。
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    destination = options.output.expanduser().resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        parser.error('Destination must be absent or an empty directory; nothing will be overwritten.')
    protected = [PROJECT, WORKSPACE / '复现实验', WORKSPACE / '阅读材料',
                 WORKSPACE / '复现指导书', WORKSPACE / '复现准备',
                 WORKSPACE / '复现工作区/SimRec']
    if any(destination == folder or destination.is_relative_to(folder) for folder in protected):
        parser.error('Destination must be outside the live source/data directories.')
    files = selected_files()
    data = data_manifest()
    template = fresh_template(destination)
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for source in files:
        relative = source.relative_to(WORKSPACE)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = sha256(source)
        shutil.copy2(source, target)
        after = sha256(target)
        if before != after or sha256(source) != before:
            raise RuntimeError('Source changed while copying or copy hash mismatch: ' + str(relative))
        copied.append({'path': relative.as_posix(), 'source_path': relative.as_posix(),
                       'sha256': after, 'bytes': target.stat().st_size, 'mode': 'copy2_verified'})
    generated = []
    plan_path = destination / PROJECT_RELATIVE / '实验计划.json'
    write_json(plan_path, template)
    data_path = destination / 'DATA_MANIFEST.json'
    write_json(data_path, {'stage': 'source_only_no_data_included', 'files': data})
    readme_path = destination / 'README.md'
    readme_path.write_text(readme(), encoding='utf-8')
    for path in (plan_path, data_path, readme_path):
        generated.append({'path': path.relative_to(destination).as_posix(),
                          'sha256': sha256(path), 'bytes': path.stat().st_size,
                          'mode': 'generated_export_artifact'})
    write_json(destination / 'SOURCE_MANIFEST.json', {
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'stage': 'reviewable_source_export_not_final_assignment',
        'copied_source_files': copied, 'generated_files': generated,
        'data_files_excluded': len(data), 'training_started': False,
        'historical_results_modified': False,
    })
    print(json.dumps({'destination': str(destination), 'copied_source_files': len(copied),
                      'generated_files': len(generated), 'data_files_excluded': len(data)},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
