import csv
import datetime
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from FedRecEngine import FedRecEngine
from data import ITEM_TO_CLUSTER, NUM_CLUSTERS, SampleGenerator
from parser import parse_args
from utils import initLogging


DATASET_SIZES = {
    'ml-100k': (943, 1682),
    'ml-1m': (6040, 3706),
    'lastfm-2k': (1600, 12454),
    'amazon': (8072, 11830),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_ratings(dataset):
    dataset_dir = Path('data') / dataset / 'ratings.dat'
    if dataset == 'ml-1m':
        rating = pd.read_csv(dataset_dir, sep='::', header=None,
                             names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    elif dataset in {'ml-100k', 'lastfm-2k'}:
        rating = pd.read_csv(dataset_dir, sep=',', header=None,
                             names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    elif dataset == 'amazon':
        rating = pd.read_csv(dataset_dir, sep=',', header=None,
                             names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
        rating = rating.sort_values(by='uid', ascending=True)
    else:
        raise ValueError(f'Unsupported dataset: {dataset}')

    user_id = rating[['uid']].drop_duplicates().reindex()
    user_id['userId'] = np.arange(len(user_id))
    rating = pd.merge(rating, user_id, on=['uid'], how='left')
    item_id = rating[['mid']].drop_duplicates()
    item_id['itemId'] = np.arange(len(item_id))
    rating = pd.merge(rating, item_id, on=['mid'], how='left')
    return rating[['userId', 'itemId', 'rating', 'timestamp']]


def calculate_users_cluster_weights(rating):
    rating = rating.copy()
    rating['cluster'] = rating['itemId'].map(ITEM_TO_CLUSTER)
    rating = rating.dropna(subset=['cluster'])
    rating['cluster'] = rating['cluster'].astype(int)

    user_cluster_interactions = rating.groupby(['userId', 'cluster']).size().unstack(fill_value=0)
    unique_items = rating[['itemId', 'cluster']].drop_duplicates()
    cluster_totals = unique_items['cluster'].value_counts()

    users_weights = {}
    for user_id, row in user_cluster_interactions.iterrows():
        total_interactions = float(row.sum())
        weighted_sum = 0.0
        cluster_weights = {}
        for cluster_id, count in row.items():
            cluster_total = float(cluster_totals.get(cluster_id, 0))
            if cluster_total > 0:
                cluster_weight = total_interactions * float(count) / cluster_total
                cluster_weights[int(cluster_id)] = cluster_weight
                weighted_sum += cluster_weight
        users_weights[int(user_id)] = {
            'scalar': weighted_sum,
            'clusters': cluster_weights,
        }
    return users_weights


def write_result(config, result):
    result_dir = Path(config['result_dir'])
    result_dir.mkdir(parents=True, exist_ok=True)
    run_name = config['run_name'] or f"{config['model_name']}_{config['dataset']}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"

    payload = {**config, **result}
    json_path = result_dir / f'{run_name}.json'
    csv_path = result_dir / 'summary.csv'

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=sorted(payload.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow({key: payload.get(key) for key in sorted(payload.keys())})

    logging.info('Result JSON: %s', json_path)
    logging.info('Result CSV: %s', csv_path)


def train(config):
    set_seed(config['seed'])
    config['num_users'], config['num_items'] = DATASET_SIZES[config['dataset']]

    path = Path('log')
    current_time = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    logname = path / f"{config['model_name']}_{config['dataset']}_{current_time}.txt"
    initLogging(str(logname))

    logging.info('Training Configuration:\n%s', json.dumps(config, indent=2, ensure_ascii=False))
    logging.info('Detected %d item clusters for %s', NUM_CLUSTERS, config['dataset'])

    engine = FedRecEngine(config, config['model_name'])
    rating = load_ratings(config['dataset'])
    users_weights = calculate_users_cluster_weights(rating)

    logging.info('Range of userId is [%s, %s]', rating.userId.min(), rating.userId.max())
    logging.info('Range of itemId is [%s, %s]', rating.itemId.min(), rating.itemId.max())

    sample_generator = SampleGenerator(ratings=rating)
    validate_data = sample_generator.validate_data
    test_data = sample_generator.test_data

    hit_ratio_list, ndcg_list = [], []
    val_hr_list, val_ndcg_list = [], []
    train_loss_list, test_loss_list, val_loss_list = [], [], []
    best_selection_score = -1.0
    final_test_round = 0
    total_time_list = []

    start_time = time.time()
    stale_rounds = 0
    round_id = 0

    while round_id < config['num_round']:
        iteration_start = time.time()
        logging.info('-' * 80)
        logging.info('Round %s starts !', round_id)

        all_train_data = sample_generator.store_all_train_data(config['num_negative'])
        logging.info('Training phase!')
        tr_loss = engine.fed_train_a_round(all_train_data, users_weights, round_id=round_id)
        train_loss_list.append(tr_loss)

        logging.info('Validating phase!')
        val_hit_ratio, val_ndcg, v_loss = engine.fed_evaluate(validate_data, NUM_CLUSTERS)
        val_loss_list.append(v_loss)
        val_hr_list.append(float(val_hit_ratio))
        val_ndcg_list.append(float(val_ndcg))
        logging.info('[Evaluating Epoch %s] HR@10 = %.4f, NDCG@10 = %.4f', round_id, val_hit_ratio, val_ndcg)

        logging.info('Testing phase!')
        hit_ratio, ndcg, te_loss = engine.fed_evaluate(test_data, NUM_CLUSTERS)
        test_loss_list.append(te_loss)
        hit_ratio_list.append(float(hit_ratio))
        ndcg_list.append(float(ndcg))
        logging.info('[Testing Epoch %s] HR@10 = %.4f, NDCG@10 = %.4f', round_id, hit_ratio, ndcg)

        iteration_time = time.time() - iteration_start
        total_time_list.append(iteration_time)
        logging.info('Iteration %s time: %.4f seconds', round_id + 1, iteration_time)

        metric_values = {
            'val_hr': float(val_hit_ratio),
            'val_ndcg': float(val_ndcg),
            'test_hr': float(hit_ratio),
            'test_ndcg': float(ndcg),
        }
        selection_score = metric_values[config['selection_metric']]
        if selection_score >= best_selection_score:
            best_selection_score = selection_score
            final_test_round = round_id
            stale_rounds = 0
        else:
            stale_rounds += 1
            if config['early_stopping_enabled'] and stale_rounds > config['early_stopping_rounds']:
                logging.info('Early stopping at round %s', round_id)
                break

        round_id += 1

    total_time = time.time() - start_time
    report_round = final_test_round
    if config.get('report_round', -1) >= 0:
        report_round = min(int(config['report_round']), len(hit_ratio_list) - 1)

    result = {
        'best_round': final_test_round,
        'report_round': report_round,
        'best_val_hr10': val_hr_list[final_test_round],
        'best_val_ndcg10': val_ndcg_list[final_test_round],
        'best_test_hr10': hit_ratio_list[final_test_round],
        'best_test_ndcg10': ndcg_list[final_test_round],
        'report_val_hr10': val_hr_list[report_round],
        'report_val_ndcg10': val_ndcg_list[report_round],
        'report_test_hr10': hit_ratio_list[report_round],
        'report_test_ndcg10': ndcg_list[report_round],
        'last_test_hr10': hit_ratio_list[-1],
        'last_test_ndcg10': ndcg_list[-1],
        'rounds_completed': len(hit_ratio_list),
        'selection_metric': config['selection_metric'],
        'best_selection_score': best_selection_score,
        'total_time_seconds': total_time,
        'avg_round_time_seconds': float(np.mean(total_time_list)) if total_time_list else 0.0,
        'hit_list': hit_ratio_list,
        'ndcg_list': ndcg_list,
        'val_hr_list': val_hr_list,
        'val_ndcg_list': val_ndcg_list,
    }

    logging.info('AdapFedRec finished !')
    logging.info('Best test HR@10: %.4f, NDCG@10: %.4f at round %s',
                 result['best_test_hr10'], result['best_test_ndcg10'], final_test_round)
    write_result(config, result)
    return result


if __name__ == '__main__':
    args = parse_args()
    train(vars(args))
