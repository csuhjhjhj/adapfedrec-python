import torch
from engine import Engine
import torch.nn.functional as F

class MLP(torch.nn.Module):
    def __init__(self, config):
        super(MLP, self).__init__()
        self.config = config
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)

        # 增加额外的线性层
        self.linear1 = torch.nn.Linear(in_features=self.latent_dim, out_features=128)  # 第一层线性层
        self.linear2 = torch.nn.Linear(in_features=128, out_features=64)  # 第二层线性层
        self.affine_output = torch.nn.Linear(in_features=64, out_features=1)  # 原有的线性层现在作为最后一层

        self.logistic = torch.nn.Sigmoid()

    def forward(self, user_indices, item_indices):
        item_embedding = self.embedding_item(item_indices)

        # 通过新增加的线性层
        x = self.linear1(item_embedding)
        x = torch.nn.ReLU()(x)  # 添加ReLU激活函数
        x = self.linear2(x)
        x = torch.nn.ReLU()(x)  # 添加ReLU激活函数

        logits = self.affine_output(x)
        rating = self.logistic(logits)
        return rating

    def init_weight(self):
        pass

    def load_pretrain_weights(self):
        pass

    def get_trainable_parameters(self):
        return self.parameters()


class PaperMLP(torch.nn.Module):
    """MLP scorer used by the AdapFedRec paper reproduction.

    The paper experiments use a single item embedding and a sigmoid scoring
    layer. The former hidden-layer variant is kept available through
    ``--mlp_arch deep`` for backward compatibility with local exploratory runs.
    """

    def __init__(self, config):
        super(PaperMLP, self).__init__()
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']
        self.arch = config.get('mlp_arch', 'simple')
        self.embedding_item = torch.nn.Embedding(
            num_embeddings=self.num_items,
            embedding_dim=self.latent_dim,
        )

        if self.arch == 'simple':
            self.affine_output = torch.nn.Linear(self.latent_dim, 1)
        elif self.arch == 'deep':
            self.linear1 = torch.nn.Linear(self.latent_dim, 128)
            self.linear2 = torch.nn.Linear(128, 64)
            self.affine_output = torch.nn.Linear(64, 1)
        else:
            raise ValueError(f'Unsupported MLP architecture: {self.arch}')

        self.logistic = torch.nn.Sigmoid()

    def forward(self, user_indices, item_indices):
        item_embedding = self.embedding_item(item_indices)
        if self.arch == 'deep':
            item_embedding = F.relu(self.linear1(item_embedding))
            item_embedding = F.relu(self.linear2(item_embedding))
        logits = self.affine_output(item_embedding)
        return self.logistic(logits)

    def init_weight(self):
        pass

    def load_pretrain_weights(self):
        pass

    def get_trainable_parameters(self):
        return self.parameters()


class FedMF(torch.nn.Module):
    def __init__(self, config):
        super(FedMF, self).__init__()
        self.num_users = config['num_users']
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']

        self.embedding_user = torch.nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)
        self.logistic = torch.nn.Sigmoid()
    def forward(self, user_indices, item_indices):
        user_embedding = self.embedding_user(user_indices)
        item_embedding = self.embedding_item(item_indices)
        prediction = (user_embedding * item_embedding).sum(1)
        rating = self.logistic(prediction)  # 使用 Sigmoid 函数压缩输出值到 0 到 1 范围内
        return rating
    def get_trainable_parameters(self):
        return self.parameters()
class FedNCF(torch.nn.Module):
    def __init__(self, config):
        super(FedNCF, self).__init__()
        self.num_users = config['num_users']
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']
        self.layer_sizes = config['layers']

        self.embedding_user = torch.nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)

        # 这里我们首先确认 layer_sizes 是一个包含层尺寸的列表
        assert isinstance(self.layer_sizes, list), "layers config should be a list of layer sizes"

        # 接着我们创建全连接层
        input_size = self.latent_dim * 2  # 假设输入尺寸是两个嵌入向量的拼接
        self.fc_layers = torch.nn.ModuleList()
        for out_size in self.layer_sizes:
            self.fc_layers.append(torch.nn.Linear(input_size, out_size))
            input_size = out_size  # 更新输入尺寸为下一层的输入

        # 最后一层的输出尺寸应该是 1
        self.affine_output = torch.nn.Linear(in_features=input_size, out_features=1)
        self.logistic = torch.nn.Sigmoid()

    def forward(self, user_indices, item_indices):
        user_embedding = self.embedding_user(user_indices)
        item_embedding = self.embedding_item(item_indices)
        vector = torch.cat([user_embedding, item_embedding], dim=-1)
        for layer in self.fc_layers:
            vector = layer(vector)
            vector = torch.nn.ReLU()(vector)
        logits = self.affine_output(vector)
        rating = self.logistic(logits)
        return rating
    def get_trainable_parameters(self):
        return self.parameters()

class NGCF(torch.nn.Module):
    def __init__(self, config):
        super(NGCF, self).__init__()
        self.config = config
        self.num_users = config['num_users']
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']
        self.layers = config['layers']

        # 用户和物品的嵌入层
        self.embedding_user = torch.nn.Embedding(num_embeddings=self.num_users, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)

        # 图卷积层
        self.gc_layers = torch.nn.ModuleList()
        self.bi_interaction_layers = torch.nn.ModuleList()
        for idx, (in_size, out_size) in enumerate(zip(self.layers[:-1], self.layers[1:])):
            self.gc_layers.append(torch.nn.Linear(in_size, out_size))
            self.bi_interaction_layers.append(torch.nn.Linear(out_size, out_size))

        # 最终的输出层
        self.affine_output = torch.nn.Linear(in_features=self.layers[-1], out_features=1)
        self.logistic = torch.nn.Sigmoid()

    def forward(self, user_indices, item_indices):
        # 获取用户和物品的嵌入
        user_embedding = self.embedding_user(user_indices)
        item_embedding = self.embedding_item(item_indices)

        # 图卷积层
        for idx, layer in enumerate(self.gc_layers):
            user_embedding = layer(user_embedding)
            item_embedding = layer(item_embedding)
            # 双线性交互
            bi_interaction = self.bi_interaction_layers[idx](user_embedding * item_embedding)
            user_embedding = user_embedding + bi_interaction
            item_embedding = item_embedding + bi_interaction
            user_embedding = F.relu(user_embedding)
            item_embedding = F.relu(item_embedding)

        # 预测评分
        prediction = (user_embedding * item_embedding).sum(dim=1)
        return self.logistic(prediction)

    def get_trainable_parameters(self):
        return self.parameters()

    def init_weight(self):
        pass

    def load_pretrain_weights(self):
        pass

class FedRecEngine(Engine):
    def __init__(self, config, model_type):
        super(FedRecEngine, self).__init__(config)
        self.model = self.create_model(config, model_type)

        if config['use_cuda'] is True:
            # use_cuda(True, config['device_id'])
            self.model.cuda()

        self.optimizer = torch.optim.SGD(
            params=self.model.get_trainable_parameters(),
            lr=config['lr'], weight_decay=config['l2_regularization']
        )

    def create_model(self, config, model_type):
        if model_type == 'MLP':
            return PaperMLP(config)
        elif model_type == 'MF':
            return FedMF(config)
        elif model_type == 'NCF':
            return FedNCF(config)
        elif model_type == 'NGCF':
            return NGCF(config)
        else:
            raise ValueError("Unknown model type")

    # ... [其他方法] ...

