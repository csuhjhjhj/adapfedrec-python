import ast
import random
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from parser import parse_args


config = vars(parse_args())
random.seed(0)


def load_item_clusters(dataset):
    cluster_path = Path('pre_cal') / f'{dataset}-new.csv'
    if not cluster_path.exists():
        raise FileNotFoundError(
            f'Missing cluster file: {cluster_path}. Run ItemClusterGenerator.py first.'
        )

    clustered_items_df = pd.read_csv(cluster_path)
    clustered_items_df['cluster_items'] = clustered_items_df['cluster_items'].apply(ast.literal_eval)

    item_to_cluster = {}
    for _, row in clustered_items_df.iterrows():
        for item in row['cluster_items']:
            item_to_cluster[int(item)] = int(row['cluster_label'])
    return item_to_cluster, len(clustered_items_df['cluster_label'].unique())


ITEM_TO_CLUSTER, NUM_CLUSTERS = load_item_clusters(config['dataset'])


class UserItemRatingDataset(Dataset):
    """Wrapper, convert <user, item, rating> tensors into a PyTorch Dataset."""

    def __init__(self, user_tensor, item_tensor, target_tensor):
        self.user_tensor = user_tensor
        self.item_tensor = item_tensor
        self.target_tensor = target_tensor

    def __getitem__(self, index):
        return self.user_tensor[index], self.item_tensor[index], self.target_tensor[index]

    def __len__(self):
        return self.user_tensor.size(0)


class SampleGenerator(object):
    """Construct train/validation/test samples for implicit-feedback recommendation."""

    def __init__(self, ratings):
        assert 'userId' in ratings.columns
        assert 'itemId' in ratings.columns
        assert 'rating' in ratings.columns

        self.ratings = ratings
        self.preprocess_ratings = self._binarize(ratings)
        self.user_pool = set(self.ratings['userId'].unique())
        self.item_pool = set(self.ratings['itemId'].unique())
        self.item_popularity = self.ratings.groupby('itemId').size().to_dict()
        self.use_kmeans_neg_sampling = bool(config['use_kmeans_neg_sampling'])
        self.eval_kmeans_neg_sampling = bool(config['eval_kmeans_neg_sampling'])
        if config.get('eval_kmeans_inherit_train', 0):
            self.eval_kmeans_neg_sampling = self.use_kmeans_neg_sampling
        self.num_negative_sample = config['num_negative_sample']
        self.train_ratings, self.val_ratings, self.test_ratings = self._split_loo(self.preprocess_ratings)
        self.train_negatives = self._sample_negative(
            ratings,
            self.num_negative_sample * 2,
            use_kmeans=self.use_kmeans_neg_sampling,
        )
        self.eval_negatives = self._sample_negative(
            ratings,
            self.num_negative_sample * 2,
            use_kmeans=self.eval_kmeans_neg_sampling,
        )

    def _binarize(self, ratings):
        ratings = deepcopy(ratings)
        ratings.loc[ratings['rating'] > 0, 'rating'] = 1.0
        return ratings

    def _split_loo(self, ratings):
        ratings = deepcopy(ratings)
        ratings['rank_latest'] = ratings.groupby(['userId'])['timestamp'].rank(method='first', ascending=False)
        test = ratings[ratings['rank_latest'] == 1]
        val = ratings[ratings['rank_latest'] == 2]
        train = ratings[ratings['rank_latest'] > 2]
        assert train['userId'].nunique() == test['userId'].nunique() == val['userId'].nunique()
        assert len(train) + len(test) + len(val) == len(ratings)
        return (
            train[['userId', 'itemId', 'rating']],
            val[['userId', 'itemId', 'rating']],
            test[['userId', 'itemId', 'rating']],
        )

    def _sample_from_clusters(self, negative_items, total_samples):
        return self._sample_from_cluster_groups(self._cluster_negative_items(negative_items), total_samples)

    def _cluster_negative_items(self, negative_items):
        clustered_negatives = {}
        unclustered = []
        for item in negative_items:
            cluster = ITEM_TO_CLUSTER.get(int(item))
            if cluster is None:
                unclustered.append(item)
            else:
                clustered_negatives.setdefault(cluster, []).append(item)
        return {'clusters': clustered_negatives, 'unclustered': unclustered}

    def _sample_from_cluster_groups(self, grouped_items, total_samples, random_ratio=None, positive_item=None,
                                    mutate=False):
        clustered_negatives = grouped_items['clusters'] if mutate else {
            cluster: list(items)
            for cluster, items in grouped_items['clusters'].items()
        }
        unclustered = list(grouped_items['unclustered'])
        if config.get('cdens_strategy', 'original') == 'adaptive':
            return self._sample_adaptive_cluster_negatives(
                clustered_negatives,
                unclustered,
                total_samples,
                positive_item,
                random_ratio,
            )
        if config.get('cdens_strategy', 'original') == 'original':
            selected = self._sample_original_cluster_round_robin(clustered_negatives, total_samples)
            if len(selected) < total_samples:
                candidates = [item for items in clustered_negatives.values() for item in items] + unclustered
                if candidates:
                    selected.extend(random.choices(candidates, k=total_samples - len(selected)))
            return selected[:total_samples]

        for items in clustered_negatives.values():
            self._order_negative_items(items)
        random.shuffle(unclustered)

        candidates = [item for items in clustered_negatives.values() for item in items] + unclustered
        selected = []
        selected_set = set()
        if random_ratio is not None and candidates:
            random_count = min(total_samples, int(round(total_samples * random_ratio)))
            if random_count <= len(candidates):
                random_items = random.sample(candidates, random_count)
            else:
                random_items = random.sample(candidates, len(candidates))
                random_items.extend(random.choices(candidates, k=random_count - len(candidates)))
            selected.extend(random_items)
            selected_set.update(random_items)

        cluster_keys = list(clustered_negatives.keys())
        if config.get('cdens_cluster_with_replacement', 1) and cluster_keys:
            cursor = 0
            while len(selected) < total_samples:
                cluster = cluster_keys[cursor % len(cluster_keys)]
                if clustered_negatives[cluster]:
                    selected.append(random.choice(clustered_negatives[cluster]))
                cursor += 1
        while len(selected) < total_samples and cluster_keys:
            for cluster in list(cluster_keys):
                if not clustered_negatives[cluster]:
                    cluster_keys.remove(cluster)
                    continue
                item = clustered_negatives[cluster].pop()
                if item in selected_set and candidates:
                    continue
                selected.append(item)
                selected_set.add(item)
                if len(selected) >= total_samples:
                    break

        remaining = [item for items in clustered_negatives.values() for item in items] + unclustered
        random.shuffle(remaining)
        while len(selected) < total_samples and remaining:
            item = remaining.pop()
            if item in selected_set and candidates:
                continue
            selected.append(item)
            selected_set.add(item)

        if len(selected) < total_samples and candidates:
            selected.extend(random.choices(candidates, k=total_samples - len(selected)))

        return selected[:total_samples]

    def _sample_adaptive_cluster_negatives(self, clustered_negatives, unclustered, total_samples,
                                           positive_item=None, random_ratio=None):
        random.shuffle(unclustered)

        candidates = [item for items in clustered_negatives.values() for item in items] + unclustered
        if not candidates:
            return []
        fallback_candidates = list(candidates)

        selected = []
        selected_set = set()
        positive_cluster = ITEM_TO_CLUSTER.get(int(positive_item)) if positive_item is not None else None
        focus_ratio = float(config.get('cdens_focus_ratio', 0.5))
        random_ratio = float(config.get('cdens_random_ratio', 0.2) if random_ratio is None else random_ratio)
        focus_count = int(round(total_samples * focus_ratio))
        random_count = int(round(total_samples * random_ratio))
        diverse_count = max(total_samples - focus_count - random_count, 0)

        def take_from_pool(pool, count):
            taken = []
            if not pool or count <= 0:
                return taken
            while pool and len(taken) < count:
                item = pool.pop()
                if item in selected_set:
                    continue
                taken.append(item)
                selected_set.add(item)
            return taken

        if positive_cluster in clustered_negatives:
            selected.extend(take_from_pool(clustered_negatives[positive_cluster], focus_count))

        cluster_keys = list(clustered_negatives.keys())
        random.shuffle(cluster_keys)
        while len(selected) < focus_count and cluster_keys:
            cluster = cluster_keys.pop(0)
            if cluster == positive_cluster:
                continue
            selected.extend(take_from_pool(clustered_negatives.get(cluster, []), 1))

        cluster_keys = list(clustered_negatives.keys())
        cursor = 0
        while diverse_count > 0 and cluster_keys:
            cluster = cluster_keys[cursor % len(cluster_keys)]
            before = len(selected)
            selected.extend(take_from_pool(clustered_negatives.get(cluster, []), 1))
            if len(selected) > before:
                diverse_count -= 1
            cursor += 1
            if cursor > len(cluster_keys) * max(total_samples, 1):
                break

        selected.extend(take_from_pool(candidates, random_count))
        if len(selected) < total_samples:
            selected.extend(take_from_pool(candidates, total_samples - len(selected)))
        if len(selected) < total_samples:
            selected.extend(random.choices(fallback_candidates, k=total_samples - len(selected)))
        return selected[:total_samples]

    def _new_mutable_cluster_groups(self, grouped_items):
        clustered_negatives = {
            cluster: list(items)
            for cluster, items in grouped_items['clusters'].items()
        }
        for items in clustered_negatives.values():
            self._order_negative_items(items)
        return {
            'clusters': clustered_negatives,
            'unclustered': list(grouped_items['unclustered']),
        }

    def _sample_original_cluster_round_robin(self, clustered_negatives, total_samples):
        selected = []
        cluster_items = {
            cluster: list(items)
            for cluster, items in clustered_negatives.items()
            if cluster is not None and items
        }
        cluster_keys = list(cluster_items.keys())
        while len(selected) < total_samples and cluster_keys:
            for cluster in list(cluster_keys):
                items = cluster_items.get(cluster, [])
                if not items:
                    cluster_keys.remove(cluster)
                    continue
                selected_item = random.choice(items)
                items.remove(selected_item)
                selected.append(selected_item)
                if len(selected) >= total_samples:
                    break
        return selected

    def _order_negative_items(self, items):
        popularity_bias = config.get('cdens_popularity_bias', 'hard')
        easy_ratio = float(config.get('cdens_easy_ratio', 0.7))
        random.shuffle(items)
        if popularity_bias == 'hard':
            items.sort(key=lambda item: self.item_popularity.get(int(item), 0))
            return
        if popularity_bias == 'easy':
            items.sort(key=lambda item: self.item_popularity.get(int(item), 0), reverse=True)
            return
        if easy_ratio <= 0:
            return
        items.sort(key=lambda item: self.item_popularity.get(int(item), 0), reverse=True)
        easy_count = int(round(len(items) * min(easy_ratio, 1.0)))
        easy = sorted(items[-easy_count:], key=lambda item: self.item_popularity.get(int(item), 0), reverse=True)
        hard = items[:-easy_count] if easy_count else items
        random.shuffle(hard)
        items[:] = hard + easy

    def _sample_negative(self, ratings, total_samples, use_kmeans):
        interact_status = ratings.groupby('userId')['itemId'].apply(set).reset_index().rename(
            columns={'itemId': 'interacted_items'}
        )
        interact_status['negative_items'] = interact_status['interacted_items'].apply(lambda x: self.item_pool - x)
        if use_kmeans:
            interact_status['clustered_negative_items'] = interact_status['negative_items'].apply(
                self._cluster_negative_items
            )
            interact_status['negative_samples'] = interact_status['clustered_negative_items'].apply(
                lambda x: self._sample_from_cluster_groups(x, total_samples)
            )
        else:
            interact_status['negative_samples'] = interact_status['negative_items'].apply(
                lambda x: random.sample(sorted(x), min(total_samples, len(x)))
            )
        columns = ['userId', 'negative_items', 'negative_samples']
        if use_kmeans:
            columns.append('clustered_negative_items')
        return interact_status[columns]

    def store_all_train_data(self, num_negatives):
        users, items, ratings = [], [], []
        negative_columns = ['userId', 'negative_items', 'negative_samples']
        if self.use_kmeans_neg_sampling:
            negative_columns.append('clustered_negative_items')
        train_ratings = pd.merge(self.train_ratings, self.train_negatives[negative_columns], on='userId')

        grouped_train_ratings = train_ratings.groupby('userId')
        train_users = []
        for userId, user_train_ratings in grouped_train_ratings:
            train_users.append(userId)
            single_user, user_item, user_rating = [], [], []
            user_negative_items = list(user_train_ratings.iloc[0].negative_items)
            user_clustered_items = (
                user_train_ratings.iloc[0].clustered_negative_items
                if self.use_kmeans_neg_sampling
                else None
            )
            user_length = len(user_train_ratings)
            mutable_cluster_items = None
            if self.use_kmeans_neg_sampling:
                if config.get('cdens_strategy', 'original') in {'original', 'adaptive'} or config.get('cdens_resample_per_positive', 0):
                    sampled_negatives = None
                    if config.get('cdens_strategy', 'original') == 'adaptive':
                        mutable_cluster_items = self._new_mutable_cluster_groups(user_clustered_items)
                else:
                    sampled_negatives = self._sample_from_cluster_groups(
                        user_clustered_items,
                        user_length * num_negatives,
                        random_ratio=float(config.get('cdens_random_ratio', 0.6)),
                    )
            else:
                cached_samples = list(user_train_ratings.iloc[0].negative_samples)
                if len(cached_samples) < user_length * num_negatives and user_negative_items:
                    cached_samples.extend(random.choices(user_negative_items, k=user_length * num_negatives - len(cached_samples)))
                sampled_negatives = cached_samples[:user_length * num_negatives]

            for row_idx, row in enumerate(user_train_ratings.itertuples()):
                single_user.append(int(row.userId))
                user_item.append(int(row.itemId))
                user_rating.append(float(row.rating))
                if self.use_kmeans_neg_sampling and sampled_negatives is None:
                    if config.get('cdens_strategy', 'original') == 'adaptive':
                        if not any(mutable_cluster_items['clusters'].values()):
                            mutable_cluster_items = self._new_mutable_cluster_groups(user_clustered_items)
                        cluster_source = mutable_cluster_items
                    else:
                        cluster_source = user_clustered_items
                    negatives = self._sample_from_cluster_groups(
                        cluster_source,
                        num_negatives,
                        random_ratio=float(config.get('cdens_random_ratio', 0.6)),
                        positive_item=int(row.itemId),
                        mutate=config.get('cdens_strategy', 'original') == 'adaptive',
                    )
                else:
                    start = row_idx * num_negatives
                    negatives = sampled_negatives[start:start + num_negatives]
                if len(negatives) < num_negatives and user_negative_items:
                    negatives.extend(random.choices(user_negative_items, k=num_negatives - len(negatives)))
                for negative_item in negatives[:num_negatives]:
                    single_user.append(int(row.userId))
                    user_item.append(int(negative_item))
                    user_rating.append(0.0)
            users.append(single_user)
            items.append(user_item)
            ratings.append(user_rating)

        assert len(users) == len(items) == len(ratings) == len(self.user_pool)
        assert train_users == sorted(train_users)
        return [users, items, ratings]

    @property
    def validate_data(self):
        val_ratings = pd.merge(
            self.val_ratings,
            self.eval_negatives[['userId', 'negative_items', 'negative_samples']],
            on='userId',
        )
        val_users, val_items, negative_users, negative_items = [], [], [], []
        for row in val_ratings.itertuples():
            val_users.append(int(row.userId))
            val_items.append(int(row.itemId))
            if config.get('eval_negative_mode', 'sampled') == 'full':
                samples = sorted(row.negative_items)
            else:
                samples = list(row.negative_samples)[:self.num_negative_sample]
            for negative_item in samples:
                negative_users.append(int(row.userId))
                negative_items.append(int(negative_item))
        if config.get('eval_negative_mode', 'sampled') == 'sampled':
            assert len(negative_users) == self.num_negative_sample * len(val_users)
        return [
            torch.LongTensor(val_users),
            torch.LongTensor(val_items),
            torch.LongTensor(negative_users),
            torch.LongTensor(negative_items),
        ]

    @property
    def test_data(self):
        test_ratings = pd.merge(
            self.test_ratings,
            self.eval_negatives[['userId', 'negative_items', 'negative_samples']],
            on='userId',
        )
        test_users, test_items, negative_users, negative_items = [], [], [], []
        for row in test_ratings.itertuples():
            test_users.append(int(row.userId))
            test_items.append(int(row.itemId))
            if config.get('eval_negative_mode', 'sampled') == 'full':
                samples = sorted(row.negative_items)
            else:
                samples = list(row.negative_samples)[self.num_negative_sample: self.num_negative_sample * 2]
            for negative_item in samples:
                negative_users.append(int(row.userId))
                negative_items.append(int(negative_item))
        if config.get('eval_negative_mode', 'sampled') == 'sampled':
            assert len(negative_users) == self.num_negative_sample * len(test_users)
        return [
            torch.LongTensor(test_users),
            torch.LongTensor(test_items),
            torch.LongTensor(negative_users),
            torch.LongTensor(negative_items),
        ]
