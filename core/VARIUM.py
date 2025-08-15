import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.init import xavier_normal_initialization
from recbole.model.loss import EmbLoss
from recbole.utils import InputType

from torch.nn.init import xavier_normal_, constant_


class MEMNet(nn.Module):
    def __init__(self,
                 dim,
                 num_steps,
                 codebook_size,
                 use_sa=True,
                 tau=1.,
                 act_fn_name='softmax',
                 dropout_rate=0.5,
                 rho_carry=0.2):
        super(MEMNet, self).__init__()
        self.dim = dim
        self.num_steps = num_steps
        self.codebook_size = codebook_size
        self.use_sa = use_sa
        self.tau = tau
        self.act_fn = act_fn_name
        self.dropout = nn.Dropout(p=dropout_rate)
        self.rho_carry = rho_carry

        memory_block = nn.Embedding(num_embeddings=self.codebook_size,
                                    embedding_dim=self.dim)

        self.memory = nn.ModuleList([
            memory_block for _ in range(self.num_steps)
        ])

        hidden_size = self.dim
        self.transform_gate = nn.Sequential(
            nn.Linear(self.dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Sigmoid()
        )

        # parameter initialization
        self.apply(xavier_normal_initialization)

    def forward(self, x):
        x_output = self._query_memory(x)

        return {
            'output': x_output
        }

    def _query_memory(self, x, normalization=True):
        """
        x: [B, K, d]
        """
        z_res = x
        z_memory_list = []
        cat_dim = -2
        for i in range(self.num_steps):
            z_memory_i = self._retrieve_memory(z_res,
                                               index=i,
                                               normalize=True)  # [B, K, d]
            if self.use_sa:
                z_memory_i = self._attention(query=z_memory_i,
                                             key=z_memory_i,
                                             normalize=True,
                                             act_fn=self.act_fn)
            z_memory_list.append(z_memory_i.unsqueeze(dim=cat_dim))

            gate_i = self.transform_gate(z_memory_i)
            z_res = (1 - gate_i) * z_res + gate_i * z_memory_i
            z_res = F.normalize(z_res, dim=-1)

        z_memory = torch.cat(z_memory_list, dim=cat_dim)  # [B, K, J, d]
        assert z_memory.shape[cat_dim] == self.num_steps
        z_memory = F.normalize(z_memory.mean(dim=cat_dim) + 1.e-10, dim=-1)

        output = self.rho_carry * x + z_memory
        if normalization:
            output = F.normalize(output, dim=-1)

        return output

    def _retrieve_memory(self, x, index, normalize=True):
        memories = F.normalize(self.memory[index].weight, dim=-1)
        return self._attention(query=x,
                               key=memories,
                               value=self.memory[index].weight,
                               normalize=normalize,
                               act_fn=self.act_fn)

    def _attention(self, query, key, value=None, normalize=True, act_fn='softmax', tau=None):
        if tau is None:
            tau = self.tau

        logit = query.matmul(key.transpose(-2, -1))  # [B, K, M]
        if act_fn == 'softmax':
            attn_score = F.softmax(logit / tau, dim=-1)
        elif act_fn == 'relu':
            attn_score = F.relu(logit)
        elif act_fn == 'silu':
            attn_score = F.silu(logit) / np.sqrt(logit.shape[-1])
        else:
            raise Exception

        attn_score = self.dropout(attn_score)
        if value is None:
            out = attn_score.matmul(key)  # [B, K, d]
        else:
            out = attn_score.matmul(value)
        if normalize:
            out = F.normalize(out, dim=-1)
        return out


class VARIUM(GeneralRecommender):
    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super(VARIUM, self).__init__(config, dataset)

        self.layers = config['encoder_hidden_size']
        self.embedding_size = config['embedding_size']
        self.drop_out = config['dropout_prob']
        self.kfac = config['kfac']
        self.tau = config['tau']
        self.nogb = config['nogb']
        self.anneal_cap = config['anneal_cap']
        self.total_anneal_steps = config['total_anneal_steps']
        self.regs = config['reg_weights']
        self.std = config['std']
        self.num_iters = config['num_iters']
        self.normalize_score = config['normalize_score']
        self.tau_dec = config['tau_dec']

        self.use_memory = config['use_memory']  # if this is False, the model returns to VALID

        self.update = 0

        self.history_item_id, self.history_item_value, _ = dataset.history_item_matrix()
        self.history_item_id = self.history_item_id.to(self.device)
        self.history_item_value = self.history_item_value.to(self.device)
        self.encode_layer_dims = [self.n_items] + self.layers + [self.embedding_size * 2]
        self.encoder = self.mlp_layers(self.encode_layer_dims)

        self.item_embedding = nn.Embedding(self.n_items, self.embedding_size)
        self.k_embedding = nn.Embedding(self.kfac, self.embedding_size)

        if self.use_memory:
            self.mem_net = MEMNet(dim=self.embedding_size,
                                  num_steps=config['num_steps'],
                                  codebook_size=config['n_memory_blocks'],
                                  use_sa=config['use_sa'],
                                  tau=config['tau_memory'],
                                  act_fn_name=config['act_fn'],
                                  dropout_rate=self.drop_out,
                                  rho_carry=config['rho_carry'])

        # parameters initialization
        self.apply(xavier_normal_initialization)

    def get_rating_matrix(self, user):
        r"""Get a batch of user's feature with the user's id and history interaction matrix.

        Args:
            user (torch.LongTensor): The input tensor that contains user's id, shape: [batch_size, ]

        Returns:
            torch.FloatTensor: The user's feature of a batch of user, shape: [batch_size, n_items]
        """
        # Following lines construct tensor of shape [B,n_items] using the tensor of shape [B,H]
        col_indices = self.history_item_id[user].flatten()
        row_indices = torch.arange(user.shape[0]).to(self.device) \
            .repeat_interleave(self.history_item_id.shape[1], dim=0)
        rating_matrix = torch.zeros(1).to(self.device).repeat(user.shape[0], self.n_items)
        rating_matrix.index_put_((row_indices, col_indices), self.history_item_value[user].flatten())
        return rating_matrix

    def mlp_layers(self, layer_dims):
        mlp_modules = []
        for i, (d_in, d_out) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            mlp_modules.append(nn.Linear(d_in, d_out))
            if i != len(layer_dims[:-1]) - 1:
                mlp_modules.append(nn.Tanh())
        return nn.Sequential(*mlp_modules)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            epsilon = torch.zeros_like(std).normal_(mean=0, std=self.std)
            return mu + epsilon * std
        else:
            return mu

    def encode(self, rating_matrix):
        items = F.normalize(self.item_embedding.weight, dim=1)  # [n_items, d]
        cores = F.normalize(self.k_embedding.weight, dim=1).unsqueeze(dim=0)  # [K, d]
        x_latent = cores

        mu_list = []
        log_var_list = []

        z_list = []
        attn_score = None

        for n_iter in range(self.num_iters):
            if self.num_iters > 1 and n_iter == self.num_iters - 1:
                x_latent = x_latent.detach()

            # cross-attention
            logit = x_latent.matmul(items.transpose(0, 1)) / self.tau  # [bsz/1, K, n_items]
            logit = logit.transpose(1, 2)

            softmax_dim = -1
            if self.nogb:
                attn_score = torch.softmax(logit, dim=softmax_dim)  # softmax over K factors
            else:
                attn_score_sample = F.gumbel_softmax(logit, tau=1., hard=False, dim=softmax_dim)
                attn_score_mode = torch.softmax(logit, dim=softmax_dim)
                attn_score = self.training * attn_score_sample + (1 - self.training) * attn_score_mode
            # attn_score: [B, K, n_items]

            x_list = []
            for k in range(self.kfac):
                attn_score_k = attn_score[:, :, k]  # [bsz, n_items]
                # encoder
                x_k = rating_matrix * attn_score_k  # [bsz, n_items]
                if self.normalize_score:
                    x_k = F.normalize(x_k, dim=1, p=2)
                x_k = F.dropout(x_k, self.drop_out, training=self.training)
                if n_iter < self.num_iters - 1:
                    x_latent_k = F.normalize(x_k.matmul(items), dim=1)
                    x_list.append(x_latent_k.unsqueeze(dim=1))
                else:
                    h = self.encoder(x_k)  # [bsz, 2 * emb_size]
                    mu = h[:, : self.embedding_size]
                    mu = F.normalize(mu, dim=1)
                    logvar = -h[:, self.embedding_size:]

                    mu_list.append(mu.unsqueeze(dim=1))
                    log_var_list.append(logvar)

                    z = self.reparameterize(mu, logvar)

                    # decoder
                    z_k = F.normalize(z, dim=1)  # [B, d]
                    z_list.append(z_k.unsqueeze(dim=1))

            # self-attention
            if n_iter < self.num_iters - 1:
                x_latent = torch.cat(x_list, dim=1)

        return {
            'z_list': torch.cat(z_list, dim=1),
            'mu_list': mu_list,
            'log_var_list': log_var_list,
            'attn_score': attn_score,
            'items': items
        }

    def decode(self, encode_outputs):
        z_list = encode_outputs['z_list']
        attn_score = encode_outputs['attn_score']
        items = encode_outputs['items']

        probs = None

        for k in range(self.kfac):
            z_k = z_list[:, k, :]
            attn_score_k = attn_score[:, :, k]

            logits_k = torch.matmul(z_k, items.transpose(0, 1)) / self.tau_dec
            probs_k = torch.exp(logits_k)
            probs_k = probs_k * attn_score_k
            probs = (probs_k if (probs is None) else (probs + probs_k))

        logits = torch.log(probs)

        return {
            'logits': logits,
            'mu_list': encode_outputs['mu_list'],
            'log_var_list': encode_outputs['log_var_list']
        }

    def forward(self, rating_matrix):
        encode_outputs = self.encode(rating_matrix)
        if self.use_memory:
            z_list = encode_outputs['z_list']  # [B, K, d]
            refined_output = self.mem_net(z_list)
            encode_outputs['z_list'] = refined_output['output']

        decode_outputs = self.decode(encode_outputs)

        return decode_outputs

    def calculate_loss(self, interaction):
        user = interaction[self.USER_ID]

        rating_matrix = self.get_rating_matrix(user)

        self.update += 1
        if self.total_anneal_steps > 0:
            anneal = min(self.anneal_cap, 1. * self.update / self.total_anneal_steps)
        else:
            anneal = self.anneal_cap

        fw_outputs = self.forward(rating_matrix)
        z = fw_outputs['logits']
        logvar = fw_outputs['log_var_list']

        kl_loss = None
        for i in range(self.kfac):
            kl_ = -0.5 * torch.mean(torch.sum(1 + logvar[i] - logvar[i].exp(), dim=1))
            kl_loss = (kl_ if (kl_loss is None) else (kl_loss + kl_))

        # CE loss
        ce_loss = -(F.log_softmax(z, 1) * rating_matrix).sum(1).mean()

        if self.regs[0] != 0 or self.regs[1] != 0:
            return ce_loss + kl_loss * anneal + self.reg_loss()

        return ce_loss + kl_loss * anneal

    def reg_loss(self):
        reg_1, reg_2 = self.regs[:2]
        loss_1 = reg_1 * self.item_embedding.weight.norm(2)
        loss_2 = reg_1 * self.k_embedding.weight.norm(2)
        loss_3 = 0
        for name, parm in self.encoder.named_parameters():
            if name.endswith('weight'):
                loss_3 = loss_3 + reg_2 * parm.norm(2)
        return loss_1 + loss_2 + loss_3

    def predict(self, interaction):

        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]

        rating_matrix = self.get_rating_matrix(user)

        scores, _, _ = self.forward(rating_matrix)

        return scores[[torch.arange(len(item)).to(self.device), item]]

    def full_sort_predict(self, interaction):
        user = interaction[self.USER_ID]

        rating_matrix = self.get_rating_matrix(user)

        fw_outputs = self.forward(rating_matrix)
        scores = fw_outputs['logits']

        return scores.view(-1)
