import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DATASET_SIZES = {
    'ml-100k': (943, 1682),
    'ml-1m': (6040, 3706),
    'lastfm-2k': (1600, 12454),
    'amazon': (8072, 11830),
}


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


def build_item_features(rating, num_users, num_items):
    rows = rating['userId'].to_numpy()
    cols = rating['itemId'].to_numpy()
    values = np.ones(len(rating), dtype=np.float32)
    interaction = csr_matrix((values, (rows, cols)), shape=(num_users, num_items))

    item_popularity = np.asarray(interaction.sum(axis=0)).reshape(-1)
    # Sparse co-occurrence summary keeps the paper's co-occurrence signal
    # without materializing a dense item-item matrix for Lastfm.
    co_counts = interaction.T @ interaction
    co_counts.setdiag(0)
    co_strength = np.asarray(co_counts.sum(axis=1)).reshape(-1)
    co_degree = np.diff(co_counts.indptr)

    grouped = rating.groupby('itemId')
    item_avg_rating = grouped['rating'].mean().reindex(range(num_items), fill_value=0)
    item_var_rating = grouped['rating'].var().fillna(0).reindex(range(num_items), fill_value=0)
    item_max_rating = grouped['rating'].max().reindex(range(num_items), fill_value=0)
    item_min_rating = grouped['rating'].min().reindex(range(num_items), fill_value=0)
    latest_timestamp = grouped['timestamp'].max().reindex(range(num_items), fill_value=0)
    earliest_timestamp = grouped['timestamp'].min().reindex(range(num_items), fill_value=0)
    time_span = latest_timestamp - earliest_timestamp

    features = pd.DataFrame({
        'avg_rating': item_avg_rating,
        'var_rating': item_var_rating,
        'max_rating': item_max_rating,
        'min_rating': item_min_rating,
        'latest_timestamp': latest_timestamp,
        'earliest_timestamp': earliest_timestamp,
        'time_span': time_span,
        'popularity': item_popularity,
        'co_occurrence_strength': co_strength,
        'co_occurrence_degree': co_degree,
    })
    return features.replace([np.inf, -np.inf], 0).fillna(0)


def choose_clusters(features_scaled, min_clusters, max_clusters, seed):
    silhouette_scores = []
    cluster_range = range(min_clusters, max_clusters + 1)
    for n_clusters in cluster_range:
        kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(features_scaled)
        score = silhouette_score(features_scaled, labels)
        silhouette_scores.append(score)
        print(f'Silhouette Score for {n_clusters} clusters: {score:.6f}', flush=True)

    best_idx = int(np.argmax(silhouette_scores))
    return min_clusters + best_idx, list(cluster_range), silhouette_scores


def save_silhouette_plot(dataset, cluster_range, silhouette_scores, best_k, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(cluster_range, silhouette_scores, marker='o', label='Silhouette Score')
    best_score = silhouette_scores[cluster_range.index(best_k)]
    plt.scatter(best_k, best_score, color='red', s=80, zorder=5, label=f'Best k={best_k}')
    plt.axvline(x=best_k, color='red', linestyle='--', linewidth=1)
    plt.xlabel('Number of clusters')
    plt.ylabel('Average silhouette coefficient')
    plt.title(f'Silhouette Scores - {dataset}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f'{dataset}-silhouette.png', dpi=300)
    plt.close()


def save_cluster_file(dataset, labels, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    clustered_items_df = pd.DataFrame({'itemId': np.arange(len(labels)), 'cluster_label': labels})
    clusters = {
        int(label): clustered_items_df[clustered_items_df['cluster_label'] == label]['itemId'].astype(int).tolist()
        for label in sorted(set(labels))
    }
    clustered_items_df['cluster_items'] = clustered_items_df['cluster_label'].apply(lambda x: clusters[int(x)])
    output_filename = output_dir / f'{dataset}-new.csv'
    clustered_items_df.to_csv(output_filename, index=False)
    print(f'Clustered items saved to {output_filename}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=list(DATASET_SIZES.keys()), default='ml-100k')
    parser.add_argument('--min_clusters', type=int, default=2)
    parser.add_argument('--max_clusters', type=int, default=79)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output_dir', default='pre_cal')
    parser.add_argument('--figure_dir', default='pic')
    return parser.parse_args()


def main():
    args = parse_args()
    num_users, num_items = DATASET_SIZES[args.dataset]
    rating = load_ratings(args.dataset)
    features = build_item_features(rating, num_users, num_items)
    features_scaled = StandardScaler().fit_transform(features.select_dtypes(include=[np.number]))

    best_k, cluster_range, silhouette_scores = choose_clusters(
        features_scaled, args.min_clusters, args.max_clusters, args.seed
    )
    print(f'Best number of clusters: {best_k}', flush=True)
    save_silhouette_plot(args.dataset, cluster_range, silhouette_scores, best_k, Path(args.figure_dir))

    kmeans = KMeans(n_clusters=best_k, random_state=args.seed, n_init=10)
    labels = kmeans.fit_predict(features_scaled)
    save_cluster_file(args.dataset, labels, Path(args.output_dir))


if __name__ == '__main__':
    main()
