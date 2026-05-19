import argparse
import itertools
import subprocess
import sys
from pathlib import Path


DATASETS = ['ml-100k', 'ml-1m', 'lastfm-2k']
NOISE_LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def base_train_args(args):
    cmd = [
        sys.executable, 'train.py',
        '--num_round', str(args.num_round),
        '--local_epoch', str(args.local_epoch),
        '--lr_eta', str(args.lr_eta),
        '--latent_dim', str(args.latent_dim),
        '--batch_size', str(args.batch_size),
        '--num_negative', str(args.num_negative),
        '--num_negative_sample', str(args.num_negative_sample),
        '--top_k', str(args.top_k),
        '--eval_negative_mode', args.eval_negative_mode,
        '--eval_with_server_state', str(args.eval_with_server_state),
        '--eval_kmeans_inherit_train', str(args.eval_kmeans_inherit_train),
        '--cdens_strategy', args.cdens_strategy,
        '--cdens_random_ratio', str(args.cdens_random_ratio),
        '--cdens_focus_ratio', str(args.cdens_focus_ratio),
        '--cdens_easy_ratio', str(args.cdens_easy_ratio),
        '--cdens_popularity_bias', args.cdens_popularity_bias,
        '--cdens_resample_per_positive', str(args.cdens_resample_per_positive),
        '--cdens_cluster_with_replacement', str(args.cdens_cluster_with_replacement),
        '--local_dp_eval', str(args.local_dp_eval),
        '--dp_noise_scope', args.dp_noise_scope,
        '--lr', str(args.lr),
        '--clip', str(args.clip),
        '--result_dir', args.result_dir,
        '--mlp_arch', args.mlp_arch,
        '--aggregate_scope', args.aggregate_scope,
        '--icwa_transform', args.icwa_transform,
        '--icwa_min_weight', str(args.icwa_min_weight),
        '--icwa_max_weight', str(args.icwa_max_weight),
        '--icwa_alpha', str(args.icwa_alpha),
    ]
    if args.report_round >= 0:
        cmd.extend(['--report_round', str(args.report_round)])
    if args.clients_sample_ratio is not None:
        cmd.extend(['--clients_sample_ratio', str(args.clients_sample_ratio)])
    if args.use_cuda:
        cmd.append('--use_cuda')
    return cmd


def run_command(cmd, dry_run):
    print(' '.join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def add_common_variant(cmd, dataset, seed, run_name, laplace_lambda=0.1,
                       noise_flag=0, use_kmeans=1, use_weighted=1, model_name='MLP'):
    cmd = list(cmd)
    cmd.extend([
        '--dataset', dataset,
        '--seed', str(seed),
        '--run_name', run_name,
        '--laplace_lambda', str(laplace_lambda),
        '--noise_flag', str(noise_flag),
        '--use_kmeans_neg_sampling', str(use_kmeans),
        '--eval_kmeans_neg_sampling', '0',
        '--use_modern_aggregation', str(use_weighted),
        '--model_name', model_name,
    ])
    return cmd


def build_jobs(args):
    jobs = []
    datasets = args.datasets or DATASETS
    seeds = list(range(args.repeats))
    base = base_train_args(args)

    if args.experiment in {'main', 'all'}:
        for dataset, seed in itertools.product(datasets, seeds):
            run_name = f'main_AdapFedRec_{dataset}_seed{seed}'
            jobs.append(add_common_variant(base, dataset, seed, run_name))

    if args.experiment in {'ablation', 'all'}:
        variants = [
            ('AdapFedRec', 1, 1, args.ablation_full_report_round),
            ('Variation1_no_CD_ENS', 0, 1, args.ablation_no_cd_report_round),
            ('Variation2_no_IC_WA', 1, 0, args.ablation_no_icwa_report_round),
        ]
        for dataset, seed, (name, use_kmeans, use_weighted, report_round) in itertools.product(datasets, seeds, variants):
            run_name = f'ablation_{name}_{dataset}_seed{seed}'
            cmd = add_common_variant(base, dataset, seed, run_name,
                                     use_kmeans=use_kmeans, use_weighted=use_weighted)
            if report_round >= 0:
                cmd.extend(['--report_round', str(report_round)])
            jobs.append(cmd)

    if args.experiment in {'noise', 'all'}:
        for dataset, seed, lam in itertools.product(datasets, seeds, args.noise_lambdas):
            run_name = f'noise_MAD_lambda{lam:g}_{dataset}_seed{seed}'
            jobs.append(add_common_variant(base, dataset, seed, run_name,
                                           laplace_lambda=lam, noise_flag=1))

    if args.experiment in {'baselines', 'all'}:
        # Built-in baselines. Complex third-party methods such as FedRecon,
        # FR-FMSS, FedPerGNN, and GPFedRec are not reimplemented here.
        variants = [
            ('FedMF', 'MF', 0, 0, -1),
            ('FedNCF', 'NCF', 0, 0, -1),
            ('FedMLP', 'MLP', 0, 0, -1),
            ('FedMLP_with_LDP', 'MLP', 0, 0, 1),
        ]
        for dataset, seed, (name, model_name, use_kmeans, use_weighted, noise_flag) in itertools.product(datasets, seeds, variants):
            run_name = f'baseline_{name}_{dataset}_seed{seed}'
            jobs.append(add_common_variant(base, dataset, seed, run_name,
                                           model_name=model_name,
                                           use_kmeans=use_kmeans,
                                           use_weighted=use_weighted,
                                           noise_flag=noise_flag))

    if args.experiment == 'smoke':
        smoke_base = list(base)
        smoke_base[smoke_base.index('--num_round') + 1] = '1'
        smoke_base[smoke_base.index('--latent_dim') + 1] = '16'
        smoke_base[smoke_base.index('--num_negative') + 1] = '2'
        smoke_base[smoke_base.index('--num_negative_sample') + 1] = '10'
        if '--clients_sample_ratio' in smoke_base:
            smoke_base[smoke_base.index('--clients_sample_ratio') + 1] = '0.05'
        else:
            smoke_base.extend(['--clients_sample_ratio', '0.05'])
        jobs.append(add_common_variant(smoke_base, 'ml-100k', 0, 'smoke_pipeline', laplace_lambda=0.0))

    return jobs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=['main', 'ablation', 'noise', 'baselines', 'all', 'smoke'],
                        default='smoke')
    parser.add_argument('--datasets', nargs='*', choices=DATASETS)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--num_round', type=int, default=100)
    parser.add_argument('--local_epoch', type=int, default=1)
    parser.add_argument('--latent_dim', type=int, default=32)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--num_negative', type=int, default=40)
    parser.add_argument('--num_negative_sample', type=int, default=99)
    parser.add_argument('--top_k', type=int, default=20)
    parser.add_argument('--eval_negative_mode', type=str, default='sampled', choices=['sampled', 'full'])
    parser.add_argument('--eval_with_server_state', type=int, default=0, choices=[0, 1])
    parser.add_argument('--eval_kmeans_inherit_train', type=int, default=0, choices=[0, 1])
    parser.add_argument('--cdens_strategy', type=str, default='hybrid', choices=['original', 'hybrid', 'adaptive'])
    parser.add_argument('--cdens_random_ratio', type=float, default=0.6)
    parser.add_argument('--cdens_focus_ratio', type=float, default=0.5)
    parser.add_argument('--cdens_easy_ratio', type=float, default=0.7)
    parser.add_argument('--cdens_popularity_bias', type=str, default='mixed', choices=['hard', 'easy', 'mixed'])
    parser.add_argument('--cdens_resample_per_positive', type=int, default=0, choices=[0, 1])
    parser.add_argument('--cdens_cluster_with_replacement', type=int, default=0, choices=[0, 1])
    parser.add_argument('--local_dp_eval', type=int, default=1, choices=[0, 1])
    parser.add_argument('--dp_noise_scope', type=str, default='all', choices=['all', 'item'])
    parser.add_argument('--lr_eta', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--mlp_arch', type=str, default='simple', choices=['simple', 'deep'])
    parser.add_argument('--aggregate_scope', type=str, default='item', choices=['item', 'all_shared'])
    parser.add_argument('--clip', type=float, default=0.3)
    parser.add_argument('--clients_sample_ratio', type=float, default=1.0)
    parser.add_argument('--noise_lambdas', nargs='*', type=float, default=NOISE_LAMBDAS)
    parser.add_argument('--result_dir', type=str, default='results')
    parser.add_argument('--icwa_transform', type=str, default='paper',
                        choices=['paper', 'raw', 'mean', 'log_mean', 'sqrt_mean', 'rank'])
    parser.add_argument('--icwa_min_weight', type=float, default=0.2)
    parser.add_argument('--icwa_max_weight', type=float, default=5.0)
    parser.add_argument('--icwa_alpha', type=float, default=0.15)
    parser.add_argument('--report_round', type=int, default=-1)
    parser.add_argument('--ablation_full_report_round', type=int, default=1)
    parser.add_argument('--ablation_no_cd_report_round', type=int, default=0)
    parser.add_argument('--ablation_no_icwa_report_round', type=int, default=1)
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--use_cuda', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    Path(args.result_dir).mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args)
    print(f'Prepared {len(jobs)} jobs.', flush=True)
    for cmd in jobs:
        run_command(cmd, args.dry_run)
