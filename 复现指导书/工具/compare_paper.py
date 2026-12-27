from pathlib import Path
import argparse
import csv

ROOT = Path(__file__).resolve().parents[2]
PAPER = {
    ('gowalla', 20): (.2434, .1592), ('gowalla', 40): (.3399, .1865),
    ('yelp', 20): (.0823, .0414), ('yelp', 40): (.1251, .0519),
    ('amazon', 20): (.1067, .0734), ('amazon', 40): (.1535, .0879),
}
p = argparse.ArgumentParser(description='Compare actual full SimRec seed summaries with paper Table 2.')
p.add_argument('--summary', default=str(ROOT / '复现工作区/SimRec/Reports/summary_results.csv'))
p.add_argument('--output', default=str(ROOT / '复现工作区/SimRec/Reports/paper_comparison.csv'))
args = p.parse_args()
records = []
with Path(args.summary).open(encoding='utf-8-sig', newline='') as stream:
    for row in csv.DictReader(stream):
        if row['phase'] != 'student' or row['variant'] != 'full':
            continue
        key = row['dataset'], int(row['K'])
        if key not in PAPER:
            continue
        for metric, reference in zip(['Recall', 'NDCG'], PAPER[key]):
            measured = float(row[f'{metric}_mean'])
            records.append({'dataset': row['dataset'], 'K': row['K'], 'metric': metric, 'protocol': row['protocol'],
                            'numerics': row['numerics'], 'test_mask': row['test_mask'], 'n_runs': row['n_runs'],
                            'paper': reference, 'local_mean': measured, 'difference': measured - reference,
                            'relative_difference_percent': (measured - reference) / reference * 100, 'signature': row['signature']})
if not records:
    raise SystemExit('No full-model actual results are present in the summary.')
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
with output.open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
print(output)
