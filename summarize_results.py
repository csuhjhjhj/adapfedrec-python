import argparse
from pathlib import Path

import pandas as pd


def infer_experiment(row):
    name = str(row.get('run_name', ''))
    if name.startswith('main_'):
        return 'main'
    if name.startswith('ablation_'):
        return 'ablation'
    if name.startswith('noise_'):
        return 'noise'
    if name.startswith('baseline_'):
        return 'baseline'
    return 'other'


def infer_method(row):
    name = str(row.get('run_name', ''))
    dataset = row.get('dataset', '')
    seed_token = f"_{dataset}_seed"
    if seed_token in name:
        method = name.split('_', 1)[1].split(seed_token)[0]
        return method
    return row.get('model_name', 'unknown')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result_dir', default='')
    parser.add_argument('--summary_csv', default='results/summary.csv')
    parser.add_argument('--output_csv', default='results/table_summary.csv')
    args = parser.parse_args()
    if args.result_dir:
        result_dir = Path(args.result_dir)
        args.summary_csv = str(result_dir / 'summary.csv')
        if args.output_csv == 'results/table_summary.csv':
            args.output_csv = str(result_dir / 'table_summary.csv')

    df = pd.read_csv(args.summary_csv)
    df['experiment'] = df.apply(infer_experiment, axis=1)
    df['method'] = df.apply(infer_method, axis=1)

    grouped = df.groupby(['experiment', 'method', 'dataset'], dropna=False).agg(
        hr10_mean=('report_test_hr10', 'mean'),
        hr10_std=('report_test_hr10', 'std'),
        ndcg10_mean=('report_test_ndcg10', 'mean'),
        ndcg10_std=('report_test_ndcg10', 'std'),
        last_hr10_mean=('last_test_hr10', 'mean'),
        last_hr10_std=('last_test_hr10', 'std'),
        last_ndcg10_mean=('last_test_ndcg10', 'mean'),
        last_ndcg10_std=('last_test_ndcg10', 'std'),
        runs=('best_test_hr10', 'count'),
    ).reset_index()

    for col in ['hr10_mean', 'hr10_std', 'ndcg10_mean', 'ndcg10_std',
                'last_hr10_mean', 'last_hr10_std', 'last_ndcg10_mean', 'last_ndcg10_std']:
        grouped[col] = grouped[col].fillna(0.0)

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(output, index=False)
    print(grouped.to_string(index=False))
    print(f'\nSaved: {output}')


if __name__ == '__main__':
    main()
