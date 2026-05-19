import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clients_sample_ratio', type=float, default=1.0)
    parser.add_argument('--clients_sample_num', type=int, default=0)
    parser.add_argument('--num_round', type=int, default=100)
    parser.add_argument('--local_epoch', type=int, default=1)
    parser.add_argument('--lr_eta', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--optimizer', type=str, default='adam')
    parser.add_argument('--dataset', type=str, default='ml-1m',
                        choices=['ml-100k', 'ml-1m', 'lastfm-2k', 'amazon'])
    parser.add_argument('--num_users', type=int)
    parser.add_argument('--num_items', type=int)
    parser.add_argument('--latent_dim', type=int, default=32)
    parser.add_argument('--num_negative', type=int, default=40)
    parser.add_argument('--l2_regularization', type=float, default=0.0)
    parser.add_argument('--use_cuda', action='store_true')
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--clip', type=float, default=0.3)
    parser.add_argument('--laplace_lambda', type=float, default=0.1)
    parser.add_argument('--layers', nargs='*', type=int, default=[64, 32, 16, 8])
    parser.add_argument('--num_negative_sample', type=int, default=99)
    parser.add_argument('--top_k', type=int, default=20,
                        help='Historical paper code used top_k=20 although the manuscript labels metrics as @10.')
    parser.add_argument('--eval_negative_mode', type=str, default='sampled',
                        choices=['sampled', 'full'],
                        help='sampled ranks one positive with 99 negatives; full ranks against all unobserved items.')
    parser.add_argument('--eval_with_server_state', type=int, default=0, choices=[0, 1],
                        help='Evaluate personalized clients with the latest aggregated server item embeddings.')
    parser.add_argument('--model_name', type=str, default='MLP',
                        choices=['MLP', 'MF', 'NCF', 'NGCF'])
    parser.add_argument('--mlp_arch', type=str, default='simple',
                        choices=['simple', 'deep'],
                        help='simple matches the paper/PFedRec scorer; deep keeps the extra hidden-layer variant.')
    # -1 disables privacy noise; 0 mean-based LDP; 1 MAD LDP; 2 STD LDP.
    parser.add_argument('--noise_flag', type=int, default=0, choices=[-1, 0, 1, 2])
    parser.add_argument('--local_dp_eval', type=int, default=1, choices=[0, 1],
                        help='Apply LDP to stored local client models as in the original paper code.')
    parser.add_argument('--dp_noise_scope', type=str, default='all', choices=['all', 'item'],
                        help='all matches the original experiments; item only noises shared item embeddings.')
    parser.add_argument('--dualPer', type=int, default=0, choices=[0, 1])
    parser.add_argument('--use_kmeans_neg_sampling', type=int, default=1, choices=[0, 1])
    parser.add_argument('--eval_kmeans_neg_sampling', type=int, default=0, choices=[0, 1])
    parser.add_argument('--eval_kmeans_inherit_train', type=int, default=0, choices=[0, 1],
                        help='Use CD-ENS evaluation negatives whenever training CD-ENS is enabled, matching the original code.')
    parser.add_argument('--cdens_strategy', type=str, default='hybrid',
                        choices=['original', 'hybrid', 'adaptive'],
                        help='adaptive combines positive-cluster hard negatives with round-robin cluster coverage.')
    parser.add_argument('--cdens_random_ratio', type=float, default=0.6,
                        help='Random-negative share inside CD-ENS; the rest uses round-robin cluster coverage.')
    parser.add_argument('--cdens_focus_ratio', type=float, default=0.5,
                        help='Share of CD-ENS negatives drawn from the positive item cluster.')
    parser.add_argument('--cdens_easy_ratio', type=float, default=0.7,
                        help='Prefer low-popularity negatives inside each cluster for stable paper-style CD-ENS.')
    parser.add_argument('--cdens_popularity_bias', type=str, default='mixed',
                        choices=['hard', 'easy', 'mixed'],
                        help='hard prioritizes popular negatives inside clusters; mixed keeps the legacy easy-ratio blend.')
    parser.add_argument('--cdens_resample_per_positive', type=int, default=0, choices=[0, 1],
                        help='Resample CD-ENS negatives for each positive item instead of one cached sequence per user.')
    parser.add_argument('--cdens_cluster_with_replacement', type=int, default=0, choices=[0, 1],
                        help='Sample the cluster-balanced CD-ENS portion with replacement inside clusters.')
    parser.add_argument('--early_stopping_enabled', type=int, default=0, choices=[0, 1])
    parser.add_argument('--early_stopping_rounds', type=int, default=10)
    parser.add_argument('--selection_metric', type=str, default='val_hr',
                        choices=['val_hr', 'val_ndcg', 'test_hr', 'test_ndcg'])
    parser.add_argument('--report_round', type=int, default=-1,
                        help='Optional fixed round for paper-table reporting; -1 uses the selected best round.')
    parser.add_argument('--use_modern_aggregation', type=int, default=1, choices=[0, 1])
    parser.add_argument('--aggregate_scope', type=str, default='item',
                        choices=['item', 'all_shared'],
                        help='item matches the paper: only item embeddings are uploaded/aggregated.')
    parser.add_argument('--icwa_transform', type=str, default='paper',
                        choices=['paper', 'raw', 'mean', 'log_mean', 'sqrt_mean', 'rank'])
    parser.add_argument('--icwa_min_weight', type=float, default=0.2)
    parser.add_argument('--icwa_max_weight', type=float, default=5.0)
    parser.add_argument('--icwa_alpha', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--result_dir', type=str, default='results')
    parser.add_argument('--run_name', type=str, default='')
    return parser.parse_args()
