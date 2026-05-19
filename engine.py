import copy
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import ITEM_TO_CLUSTER, NUM_CLUSTERS, UserItemRatingDataset
from metrics import MetronAtK
from utils import save_checkpoint


class Engine(object):
    """Federated training and evaluation engine for AdapFedRec."""

    def __init__(self, config):
        self.config = config
        self._metron = MetronAtK(top_k=config.get('top_k', 20))
        self.server_model_param = {}
        self.client_model_params = {}
        self.crit = torch.nn.BCELoss()
        self.clip = config['clip']
        self.laplace_lambda = config['laplace_lambda']
        self.num_negative_sample = config['num_negative_sample']
        self.noise_flag = config['noise_flag']
        self.item_cluster_tensor = self._build_item_cluster_tensor(config['num_items'])

    def _build_item_cluster_tensor(self, num_items):
        clusters = [ITEM_TO_CLUSTER.get(item, -1) for item in range(num_items)]
        return torch.LongTensor(clusters)

    def instance_user_train_loader(self, user_train_data):
        dataset = UserItemRatingDataset(
            user_tensor=torch.LongTensor(user_train_data[0]),
            item_tensor=torch.LongTensor(user_train_data[1]),
            target_tensor=torch.FloatTensor(user_train_data[2]),
        )
        return DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True)

    def _laplace(self, tensor, scale):
        if scale <= 0:
            return torch.zeros_like(tensor)
        dist = torch.distributions.Laplace(
            torch.tensor(0.0, device=tensor.device, dtype=tensor.dtype),
            torch.tensor(scale, device=tensor.device, dtype=tensor.dtype),
        )
        return dist.sample(tensor.shape)

    def LDP_MAD(self, tensor):
        median = torch.median(tensor)
        mad = torch.median(torch.abs(tensor - median)).item()
        clipped = torch.clamp(tensor, min=-self.clip, max=self.clip)
        return clipped + self._laplace(clipped, mad * self.laplace_lambda)

    def LDP_STD(self, tensor):
        mean = torch.mean(tensor)
        std = torch.sqrt(torch.mean((tensor - mean) ** 2)).item()
        clipped = torch.clamp(tensor, min=-self.clip, max=self.clip)
        return torch.clamp(clipped + self._laplace(clipped, std * self.laplace_lambda), min=0.0, max=1.0)

    def LDP(self, tensor):
        scale = torch.abs(torch.mean(tensor)).item()
        clipped = torch.clamp(tensor, min=-self.clip, max=self.clip)
        return torch.clamp(clipped + self._laplace(clipped, scale * self.laplace_lambda), min=0.0, max=1.0)

    def _apply_upload_noise(self, state_dict):
        noised = copy.deepcopy(state_dict)
        if self.noise_flag == -1:
            return noised
        for name, param in noised.items():
            if self.config.get('dp_noise_scope', 'all') == 'item' and name != 'embedding_item.weight':
                continue
            if self.noise_flag == 1:
                noised[name] = self.LDP_MAD(param)
            elif self.noise_flag == 2:
                noised[name] = self.LDP_STD(param)
            elif self.noise_flag == 0:
                noised[name] = self.LDP(param)
        return noised

    def fed_train_single_batch(self, model_client, batch_data, optimizer):
        users, items, ratings = batch_data[0], batch_data[1], batch_data[2].float()
        if self.config['use_cuda']:
            users, items, ratings = users.cuda(), items.cuda(), ratings.cuda()

        if isinstance(optimizer, (list, tuple)):
            score_optimizer, item_optimizer = optimizer
            score_optimizer.zero_grad()
            ratings_pred = model_client(users, items)
            loss = self.crit(ratings_pred.view(-1), ratings)
            loss.backward()
            score_optimizer.step()

            item_optimizer.zero_grad()
            ratings_pred = model_client(users, items)
            loss_i = self.crit(ratings_pred.view(-1), ratings)
            loss_i.backward()
            item_optimizer.step()
            return model_client, loss_i.item()

        optimizer.zero_grad()
        ratings_pred = model_client(users, items)
        loss = self.crit(ratings_pred.view(-1), ratings)
        loss.backward()
        optimizer.step()
        return model_client, loss.item()

    def _build_optimizers(self, model_client):
        if not bool(self.config.get('dualPer', 0)):
            return torch.optim.SGD(
                model_client.embedding_item.parameters(),
                lr=self.config['lr'] * self.config['num_items'] * self.config['lr_eta'],
                weight_decay=self.config['l2_regularization'],
            )

        item_params = []
        score_params = []
        for name, param in model_client.named_parameters():
            if not param.requires_grad:
                continue
            if name == 'embedding_item.weight':
                item_params.append(param)
            else:
                score_params.append(param)

        if item_params and score_params:
            score_optimizer = torch.optim.SGD(
                score_params,
                lr=self.config['lr'],
                weight_decay=self.config['l2_regularization'],
            )
            item_optimizer = torch.optim.SGD(
                item_params,
                lr=self.config['lr'] * self.config['num_items'] * self.config['lr_eta'],
                weight_decay=self.config['l2_regularization'],
            )
            return [score_optimizer, item_optimizer]

        return torch.optim.SGD(
            model_client.get_trainable_parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['l2_regularization'],
        )

    def _shared_state(self, state_dict):
        """Upload globally shared parameters.

        AdapFedRec/PFedRec keep the scoring function personalized and share
        item embeddings through the server. ``all_shared`` is only for
        compatibility with earlier exploratory code.
        """
        if self.config.get('aggregate_scope', 'item') == 'item':
            return {
                key: value
                for key, value in state_dict.items()
                if key == 'embedding_item.weight'
            }
        return {
            key: value
            for key, value in state_dict.items()
            if key != 'embedding_user.weight'
        }

    def _personal_state(self, state_dict):
        """Keep only the user-specific parameters on the client side."""
        if self.config.get('aggregate_scope', 'item') == 'item':
            return {
                key: value
                for key, value in state_dict.items()
                if key != 'embedding_item.weight'
            }
        return {
            key: value
            for key, value in state_dict.items()
            if key == 'embedding_user.weight'
        }

    def aggregate_clients_params(self, round_user_params, client_weights):
        if not round_user_params:
            return

        use_weighted = bool(self.config['use_modern_aggregation'])
        first_params = next(iter(round_user_params.values()))
        self.server_model_param = {
            key: torch.zeros_like(value)
            for key, value in first_params.items()
        }
        embedding_denominator = None
        if use_weighted and 'embedding_item.weight' in first_params:
            embedding_denominator = torch.zeros(
                first_params['embedding_item.weight'].shape[0],
                dtype=first_params['embedding_item.weight'].dtype,
                device=first_params['embedding_item.weight'].device,
            )

        normalized_weights = self._normalize_client_weights(round_user_params.keys(), client_weights) if use_weighted else {}
        cluster_weights = self._normalize_cluster_weights(round_user_params.keys(), client_weights) if use_weighted else {}
        if use_weighted and self.config.get('icwa_transform', 'paper') == 'paper':
            users = list(round_user_params.keys())
            raw_weights = np.array([
                max(float(self._scalar_weight(client_weights.get(user, 1.0))), 1e-12)
                for user in users
            ], dtype=np.float64)
            raw_weights = raw_weights / max(raw_weights.mean(), 1e-12)
            alpha = float(self.config.get('icwa_alpha', 0.15))
            mixed_weights = (1.0 - alpha) + alpha * raw_weights
            mixed_weights = mixed_weights / max(mixed_weights.mean(), 1e-12)
            total_weight = max(float(mixed_weights.sum()), 1e-12)
            for user, weight in zip(users, mixed_weights):
                user_params = round_user_params[user]
                for key, value in user_params.items():
                    self.server_model_param[key].data += value.data * float(weight)
            for key in self.server_model_param.keys():
                self.server_model_param[key].data /= total_weight
            return

        total_weight = 0.0
        for user, user_params in round_user_params.items():
            weight = float(normalized_weights.get(user, 1.0)) if use_weighted else 1.0
            if use_weighted:
                alpha = float(self.config.get('icwa_alpha', 0.3))
                weight = (1.0 - alpha) + alpha * weight
            total_weight += weight
            for key, value in user_params.items():
                if use_weighted and key == 'embedding_item.weight':
                    weight_vector = self._add_cluster_weighted_embedding(
                        self.server_model_param[key], value, cluster_weights.get(user, {}), weight
                    )
                    embedding_denominator += weight_vector
                else:
                    self.server_model_param[key].data += value.data * weight

        total_weight = max(total_weight, 1e-12)
        for key in self.server_model_param.keys():
            if use_weighted and key == 'embedding_item.weight':
                denom = torch.clamp(embedding_denominator.to(self.server_model_param[key].device), min=1e-12)
                self.server_model_param[key].data /= denom.unsqueeze(1)
            else:
                self.server_model_param[key].data /= total_weight

    def _aggregate_item_streaming(self, participants, users_weights, shared_state_getter):
        use_weighted = bool(self.config['use_modern_aggregation'])
        accumulator = None

        if not use_weighted:
            total_weight = 0.0
            for user in participants:
                shared_state = shared_state_getter(user)
                item_weight = shared_state['embedding_item.weight'].detach().cpu()
                if accumulator is None:
                    accumulator = torch.zeros_like(item_weight)
                accumulator += item_weight
                total_weight += 1.0
            self.server_model_param = {'embedding_item.weight': accumulator / max(total_weight, 1e-12)}
            return

        if self.config.get('icwa_transform', 'paper') == 'paper':
            raw_weights = np.array([
                max(float(self._scalar_weight(users_weights.get(user, 1.0))), 1e-12)
                for user in participants
            ], dtype=np.float64)
            raw_weights = raw_weights / max(raw_weights.mean(), 1e-12)
            alpha = float(self.config.get('icwa_alpha', 0.15))
            mixed_weights = (1.0 - alpha) + alpha * raw_weights
            mixed_weights = mixed_weights / max(mixed_weights.mean(), 1e-12)
            total_weight = max(float(mixed_weights.sum()), 1e-12)

            for user, weight in zip(participants, mixed_weights):
                shared_state = shared_state_getter(user)
                item_weight = shared_state['embedding_item.weight'].detach().cpu()
                if accumulator is None:
                    accumulator = torch.zeros_like(item_weight)
                accumulator += item_weight * float(weight)

            self.server_model_param = {'embedding_item.weight': accumulator / total_weight}
            return

        normalized_weights = self._normalize_client_weights(participants, users_weights)
        cluster_weights = self._normalize_cluster_weights(participants, users_weights)
        denominator = None

        for user in participants:
            shared_state = shared_state_getter(user)
            item_weight = shared_state['embedding_item.weight'].detach().cpu()
            if accumulator is None:
                accumulator = torch.zeros_like(item_weight)
                denominator = torch.zeros(item_weight.shape[0], dtype=item_weight.dtype)
            weight = float(normalized_weights.get(user, 1.0))
            alpha = float(self.config.get('icwa_alpha', 0.3))
            weight = (1.0 - alpha) + alpha * weight
            weight_vector = self._add_cluster_weighted_embedding(
                accumulator,
                item_weight,
                cluster_weights.get(user, {}),
                weight,
            )
            denominator += weight_vector.cpu()

        self.server_model_param = {'embedding_item.weight': accumulator / torch.clamp(denominator, min=1e-12).unsqueeze(1)}

    def _normalize_client_weights(self, users, client_weights):
        users = list(users)
        raw = np.array([max(float(self._scalar_weight(client_weights.get(user, 1.0))), 1e-12) for user in users], dtype=np.float64)
        transform = self.config.get('icwa_transform', 'log_mean')
        if transform == 'raw':
            weights = raw
        elif transform == 'mean':
            weights = raw / max(raw.mean(), 1e-12)
        elif transform == 'sqrt_mean':
            weights = np.sqrt(raw)
            weights = weights / max(weights.mean(), 1e-12)
        elif transform == 'rank':
            order = np.argsort(np.argsort(raw))
            weights = 0.5 + order / max(len(order) - 1, 1)
            weights = weights / max(weights.mean(), 1e-12)
        else:
            weights = np.log1p(raw)
            weights = weights / max(weights.mean(), 1e-12)

        min_w = float(self.config.get('icwa_min_weight', 0.2))
        max_w = float(self.config.get('icwa_max_weight', 5.0))
        weights = np.clip(weights, min_w, max_w)
        weights = weights / max(weights.mean(), 1e-12)
        return {user: float(weight) for user, weight in zip(users, weights)}

    def _scalar_weight(self, weight_info):
        if isinstance(weight_info, dict):
            return weight_info.get('scalar', 1.0)
        return weight_info

    def _cluster_weight_map(self, weight_info):
        if isinstance(weight_info, dict):
            return weight_info.get('clusters', {})
        return {}

    def _normalize_cluster_weights(self, users, client_weights):
        users = list(users)
        per_user = {user: self._cluster_weight_map(client_weights.get(user, {})) for user in users}
        normalized = {user: {} for user in users}
        for cluster_id in range(NUM_CLUSTERS):
            raw = np.array([max(float(per_user[user].get(cluster_id, 0.0)), 0.0) for user in users], dtype=np.float64)
            active = raw > 0
            if not active.any():
                continue
            transformed = np.zeros_like(raw)
            values = np.log1p(raw[active])
            values = values / max(values.mean(), 1e-12)
            values = np.clip(values, self.config.get('icwa_min_weight', 0.2), self.config.get('icwa_max_weight', 5.0))
            values = values / max(values.mean(), 1e-12)
            transformed[active] = values
            for user, value in zip(users, transformed):
                if value > 0:
                    normalized[user][cluster_id] = float(value)
        return normalized

    def _add_cluster_weighted_embedding(self, accumulator, value, user_cluster_weights, fallback_weight):
        cluster_tensor = self.item_cluster_tensor.to(value.device)
        alpha = float(self.config.get('icwa_alpha', 0.3))
        weight_vector = torch.full((value.shape[0],), float(fallback_weight), dtype=value.dtype, device=value.device)
        for cluster_id, cluster_weight in user_cluster_weights.items():
            mask = cluster_tensor == int(cluster_id)
            if mask.any():
                mixed_weight = (1.0 - alpha) + alpha * float(cluster_weight)
                weight_vector[mask] = mixed_weight
        accumulator.data += value.data * weight_vector.unsqueeze(1)
        return weight_vector

    def _load_client_state(self, user, round_id, use_server_state=True):
        user_param_dict = copy.deepcopy(self.model.state_dict())
        if user in self.client_model_params:
            for key, value in self.client_model_params[user].items():
                user_param_dict[key] = copy.deepcopy(value.data)

        if use_server_state and round_id != 0 and self.server_model_param:
            for key, value in self.server_model_param.items():
                if key in user_param_dict:
                    user_param_dict[key] = copy.deepcopy(value.data)

        if self.config['use_cuda']:
            for key in user_param_dict.keys():
                user_param_dict[key] = user_param_dict[key].cuda()
        return user_param_dict

    def fed_train_a_round(self, all_train_data, users_weights, round_id):
        if self.config['clients_sample_ratio'] <= 1:
            num_participants = max(1, int(self.config['num_users'] * self.config['clients_sample_ratio']))
            participants = random.sample(range(self.config['num_users']), num_participants)
        else:
            participants = random.sample(range(self.config['num_users']), self.config['clients_sample_num'])

        all_loss = {}
        use_weighted = bool(self.config['use_modern_aggregation'])
        aggregate_scope = self.config.get('aggregate_scope', 'item')
        aggregate_item = aggregate_scope == 'item'

        if use_weighted and self.config.get('icwa_transform', 'paper') == 'paper':
            raw_weights = np.array([
                max(float(self._scalar_weight(users_weights.get(user, 1.0))), 1e-12)
                for user in participants
            ], dtype=np.float64)
            raw_weights = raw_weights / max(raw_weights.mean(), 1e-12)
            alpha = float(self.config.get('icwa_alpha', 0.15))
            paper_weights = (1.0 - alpha) + alpha * raw_weights
            paper_weights = paper_weights / max(paper_weights.mean(), 1e-12)
        else:
            paper_weights = None
            normalized_weights = self._normalize_client_weights(participants, users_weights) if use_weighted else {}
            cluster_weights = self._normalize_cluster_weights(participants, users_weights) if use_weighted else {}

        item_accumulator = None
        item_denominator = None
        total_item_weight = 0.0

        for idx, user in enumerate(participants):
            model_client = copy.deepcopy(self.model)
            model_client.load_state_dict(self._load_client_state(user, round_id))
            model_client.train()

            optimizer = self._build_optimizers(model_client)
            user_train_data = [all_train_data[0][user], all_train_data[1][user], all_train_data[2][user]]
            user_dataloader = self.instance_user_train_loader(user_train_data)

            loss_sum = 0.0
            sample_num = 0
            for _ in range(self.config['local_epoch']):
                for batch in user_dataloader:
                    model_client, loss_u = self.fed_train_single_batch(model_client, batch, optimizer)
                    batch_size = len(batch[0])
                    loss_sum += loss_u * batch_size
                    sample_num += batch_size
            all_loss[user] = loss_sum / max(sample_num, 1)

            clean_state = copy.deepcopy(model_client.state_dict())
            local_state = self._apply_upload_noise(clean_state) if self.config.get('local_dp_eval', 1) else clean_state
            stored_state = {
                key: value.data.cpu()
                for key, value in self._personal_state(local_state).items()
            }
            if aggregate_item:
                stored_state['embedding_item.weight'] = local_state['embedding_item.weight'].detach().cpu().half()
            self.client_model_params[user] = stored_state
            if aggregate_item:
                item_weight = local_state['embedding_item.weight'].detach().cpu()
                if item_accumulator is None:
                    item_accumulator = torch.zeros_like(item_weight)
                    item_denominator = torch.zeros(item_weight.shape[0], dtype=item_weight.dtype)

                if use_weighted:
                    if paper_weights is not None:
                        weight = float(paper_weights[idx])
                        item_accumulator += item_weight * weight
                        total_item_weight += weight
                    else:
                        weight = float(normalized_weights.get(user, 1.0))
                        alpha = float(self.config.get('icwa_alpha', 0.3))
                        weight = (1.0 - alpha) + alpha * weight
                        cluster_weight_map = cluster_weights.get(user, {})
                        weight_vector = self._add_cluster_weighted_embedding(
                            item_accumulator,
                            item_weight,
                            cluster_weight_map,
                            weight,
                        )
                        item_denominator += weight_vector.cpu()
                else:
                    item_accumulator += item_weight
                    total_item_weight += 1.0
            else:
                round_participant_params = {}

        if aggregate_item:
            if use_weighted and paper_weights is not None:
                self.server_model_param = {
                    'embedding_item.weight': item_accumulator / max(total_item_weight, 1e-12)
                }
            elif use_weighted:
                self.server_model_param = {
                    'embedding_item.weight': item_accumulator / torch.clamp(item_denominator, min=1e-12).unsqueeze(1)
                }
            else:
                self.server_model_param = {
                    'embedding_item.weight': item_accumulator / max(total_item_weight, 1e-12)
                }
        else:
            round_participant_params = {}
            for user in participants:
                user_state = self._shared_state(self.client_model_params[user])
                round_participant_params[user] = {
                    key: value.detach().cpu()
                    for key, value in user_state.items()
                }
            self.aggregate_clients_params(round_participant_params, users_weights)
        return all_loss

    def fed_evaluate(self, evaluate_data, num_clusters=None):
        test_users, test_items = evaluate_data[0], evaluate_data[1]
        negative_users, negative_items = evaluate_data[2], evaluate_data[3]
        sampled_eval = self.config.get('eval_negative_mode', 'sampled') == 'sampled'
        if self.config['use_cuda']:
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()

        test_scores = None
        negative_scores = None
        all_loss = {}
        full_offsets = None
        if not sampled_eval:
            full_offsets = []
            cursor = 0
            for user in range(self.config['num_users']):
                count = int((negative_users == user).sum().item())
                full_offsets.append((cursor, cursor + count))
                cursor += count

        for user in range(self.config['num_users']):
            user_model = copy.deepcopy(self.model)
            user_model.load_state_dict(
                self._load_client_state(
                    user,
                    round_id=1,
                    use_server_state=bool(self.config.get('eval_with_server_state', 1)),
                )
            )
            user_model.eval()

            with torch.no_grad():
                test_user = test_users[user: user + 1]
                test_item = test_items[user: user + 1]
                if sampled_eval:
                    start = user * self.num_negative_sample
                    end = (user + 1) * self.num_negative_sample
                else:
                    start, end = full_offsets[user]
                    if start == end:
                        continue
                    negative_item = negative_items[start:end]
                    negative_user = negative_users[start:end]
                    test_score = user_model(test_user, test_item)
                    chunks = []
                    for chunk_start in range(0, negative_item.numel(), 4096):
                        chunk_user = negative_user[chunk_start:chunk_start + 4096]
                        chunk_item = negative_item[chunk_start:chunk_start + 4096]
                        chunks.append(user_model(chunk_user, chunk_item))
                    negative_score = torch.cat(chunks)
                    test_scores = test_score if test_scores is None else torch.cat((test_scores, test_score))
                    negative_scores = negative_score if negative_scores is None else torch.cat((negative_scores, negative_score))

                    ratings_pred = torch.cat((test_score, negative_score)).view(-1)
                    ratings = torch.zeros_like(ratings_pred)
                    ratings[0] = 1
                    all_loss[user] = self.crit(ratings_pred, ratings).item()
                    continue
                negative_user = negative_users[start:end]
                negative_item = negative_items[start:end]

                test_score = user_model(test_user, test_item)
                negative_score = user_model(negative_user, negative_item)
                test_scores = test_score if test_scores is None else torch.cat((test_scores, test_score))
                negative_scores = negative_score if negative_scores is None else torch.cat((negative_scores, negative_score))

                ratings_pred = torch.cat((test_score, negative_score)).view(-1)
                ratings = torch.zeros_like(ratings_pred)
                ratings[0] = 1
                all_loss[user] = self.crit(ratings_pred, ratings).item()

        if self.config['use_cuda']:
            test_users = test_users.cpu()
            test_items = test_items.cpu()
            test_scores = test_scores.cpu()
            negative_users = negative_users.cpu()
            negative_items = negative_items.cpu()
            negative_scores = negative_scores.cpu()

        self._metron.subjects = [
            test_users.data.view(-1).tolist(),
            test_items.data.view(-1).tolist(),
            test_scores.data.view(-1).tolist(),
            negative_users.data.view(-1).tolist(),
            negative_items.data.view(-1).tolist(),
            negative_scores.data.view(-1).tolist(),
        ]
        return self._metron.cal_hit_ratio(), self._metron.cal_ndcg(), all_loss

    def save(self, alias, epoch_id, hit_ratio, ndcg):
        assert hasattr(self, 'model'), 'Please specify the exact model !'
        model_dir = self.config['model_dir'].format(alias, epoch_id, hit_ratio, ndcg)
        save_checkpoint(self.model, model_dir)
