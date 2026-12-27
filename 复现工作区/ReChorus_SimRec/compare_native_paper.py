"""Compare verified native SimRec main summaries with transcribed Table 2 values.

Only reports are written. Training state and original results remain untouched.
The reference constants are read with ast.literal_eval, never by importing the
older comparison program (which has its own command-line side effects).
"""

import argparse
import ast
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASETS = ('gowalla', 'yelp', 'amazon')
EXPECTED_SEEDS = [42, 43, 44, 45, 46]


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def paper_constants(content):
    tree = ast.parse(content.decode('utf-8-sig'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'PAPER' for target in node.targets):
            constants = ast.literal_eval(node.value)
            expected = {(dataset, k) for dataset in DATASETS for k in (20, 40)}
            if set(constants) != expected:
                raise ValueError('Unexpected Table 2 reference keys.')
            if not all(len(values) == 2 and all(math.isfinite(v) and v > 0 for v in values)
                       for values in constants.values()):
                raise ValueError('Invalid Table 2 reference values.')
            return constants
    raise ValueError('PAPER literal was not found in the reference source.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=ROOT / 'reports/summary_results.json')
    parser.add_argument('--reference', type=Path,
                        default=ROOT.parents[1] / '复现指导书/工具/compare_paper.py')
    parser.add_argument('--output-prefix', type=Path, default=ROOT / 'reports/native_paper_comparison')
    options = parser.parse_args()
    summary_bytes = options.summary.read_bytes()
    reference_bytes = options.reference.read_bytes()
    summary = json.loads(summary_bytes.decode('utf-8-sig'))
    reference = paper_constants(reference_bytes)
    groups, records = [], []
    candidates = [group for group in summary['groups']
                  if group['model'] == 'SimRec' and group['study'] == 'main'
                  and group['dataset'] in DATASETS]
    for group in sorted(candidates, key=lambda value: (DATASETS.index(value['dataset']),
                       json.dumps(value['configuration'], sort_keys=True, ensure_ascii=False))):
        seeds = sorted(group['seeds'])
        if group['n'] != len(seeds) or len(set(seeds)) != len(seeds):
            raise ValueError('Summary seed count is inconsistent for ' + group['dataset'])
        signature = sha256(json.dumps(group['configuration'], sort_keys=True,
                                      ensure_ascii=False).encode('utf-8'))
        group_id = group['dataset'] + '_' + signature[:12]
        complete = seeds == EXPECTED_SEEDS
        current = {'group_id': group_id, 'dataset': group['dataset'], 'n': group['n'],
                   'seeds': seeds, 'expected_seeds': EXPECTED_SEEDS,
                   'five_seed_complete': complete,
                   'status': 'five_seed_complete' if complete else 'partial',
                   'configuration_sha256': signature, 'configuration': group['configuration'],
                   'evaluation_resources': group.get('evaluation_resources', []), 'metrics': []}
        for k in (20, 40):
            for name, published in zip(('RECALL', 'NDCG'), reference[group['dataset'], k]):
                metric = group['metrics'][f'{name}@{k}']
                mean, sd = metric['mean'], metric['sd']
                if not math.isfinite(mean) or (sd is not None and not math.isfinite(sd)):
                    raise ValueError('Non-finite native summary metric.')
                record = {'group_id': group_id, 'dataset': group['dataset'], 'n': group['n'],
                          'seeds': ','.join(map(str, seeds)), 'five_seed_complete': complete,
                          'metric': f'{name}@{k}', 'paper': published,
                          'local_mean': mean, 'local_sample_sd': sd,
                          'signed_difference': mean - published,
                          'absolute_difference': abs(mean - published),
                          'relative_difference_percent': (mean - published) / published * 100,
                          'configuration_sha256': signature}
                records.append(record)
                current['metrics'].append(record)
        groups.append(current)
    if not groups:
        raise ValueError('No original-data native SimRec main groups are present.')
    represented = {group['dataset'] for group in groups}
    stage_complete = represented == set(DATASETS) and all(group['five_seed_complete'] for group in groups)
    report = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'scope': 'Native ReChorus SimRec/main groups on the three original datasets only.',
        'all_three_native_main_comparisons_complete': stage_complete,
        'is_final_course_report': False,
        'summary_source': str(options.summary.resolve()), 'summary_sha256': sha256(summary_bytes),
        'summary_updated_at': summary.get('updated_at'),
        'paper_reference_source': str(options.reference.resolve()),
        'paper_reference_sha256': sha256(reference_bytes),
        'paper_reference_provenance': 'Table 2 SimRec values previously transcribed in the local guide '
                                     'section 19.1 and its comparison tool; this execution did not recheck the PDF.',
        'grouping': 'Configuration groups are kept separate, including multiple groups for one dataset.',
        'protocol': 'Original matrix splits, full-candidate multi-positive Recall/NDCG, train-only mask; '
                    'fixed native teacher seed42 and validation NDCG@20 checkpoint selection.',
        'interpretation': 'Descriptive differences only; no significance test. Teacher source and selection '
                          'protocol must be considered when interpreting differences from the paper.',
        'groups': groups,
    }
    prefix = options.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with prefix.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ['# ReChorus主模型与论文Table 2对照', '',
             f"汇总快照：{summary.get('updated_at')}。本报告只比较原三数据的SimRec主模型，课程完整作业仍未完成。", '',
             '论文参考值读取本地指导书19.1配套compare_paper.py的既有转录常量；本次没有重新查阅PDF。', '',
             '本地各组固定本次ReChorus自训seed42教师，按验证NDCG@20选模后独立测试。以下为描述性差异，未做显著性检验；解读时保留教师来源与选模协议差异。', '',
             '不同配置组分别列出；只有恰好完成42、43、44、45、46五个种子的组才标记五种子完成。', '']
    for group in groups:
        status = '五种子完成' if group['five_seed_complete'] else '**部分结果，五种子尚未完成**'
        lines += [f"## {group['dataset']}：n={group['n']}，{status}", '',
                  f"配置组：{group['group_id']}；已完成种子：{', '.join(map(str, group['seeds']))}。", '',
                  '| 指标 | 论文值 | 本地均值±样本SD | 本地−论文 | 相对差 |',
                  '|---|---:|---:|---:|---:|']
        for row in group['metrics']:
            sd = '—' if row['local_sample_sd'] is None else f"{row['local_sample_sd']:.6f}"
            lines.append(f"| {row['metric']} | {row['paper']:.4f} | {row['local_mean']:.6f}±{sd} | "
                         f"{row['signed_difference']:+.6f} | {row['relative_difference_percent']:+.2f}% |")
        lines.append('')
    lines += ['相对差为(本地均值−论文值)/论文值×100%。完整配置、输入来源SHA和精确数值见同名JSON/CSV。', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'groups': len(groups), 'five_seed_complete_groups': sum(g['five_seed_complete'] for g in groups),
                      'partial_groups': [g['dataset'] for g in groups if not g['five_seed_complete']],
                      'output_prefix': str(prefix)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
