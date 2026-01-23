import torch
import dgl
import torch.nn.functional as F
from torch.distributions import OneHotCategorical, Normal
import pyro
import copy
import numpy as np


class Node_Generator(torch.nn.Module):
    def __init__(self, in_feats, h_feats, discrete_feat, num_discrete_codes, num_continuous_codes):
        super(Node_Generator, self).__init__()
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both')
        self.conv2 = dgl.nn.GraphConv(h_feats, h_feats, norm='both')
        self.discrete_feat = discrete_feat

        if discrete_feat:
            self.generator = torch.nn.Linear(3 * h_feats + 2 * num_discrete_codes + 2 * num_continuous_codes, in_feats)
        else:
            self.generator = torch.nn.Linear(3 * h_feats + 2 * num_discrete_codes + 2 * num_continuous_codes,
                                             2 * in_feats)

        # Network for generating latent variables
        self.latent_encoder = torch.nn.Sequential(
            torch.nn.Linear(h_feats * 3, h_feats * 3),  # Input dimension: features from sum, max, and node_index
            torch.nn.LeakyReLU(),
            torch.nn.Linear(h_feats * 3, num_discrete_codes + 2 * num_continuous_codes)
            # Output parameters for discrete and continuous codes
        )
        # Restructure the Q-network (key modification)
        self.q_net = torch.nn.ModuleDict()
        if num_discrete_codes > 0:
            self.q_net['disc'] = torch.nn.Sequential(
                torch.nn.Linear(3 * h_feats, h_feats * 3),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Linear(h_feats * 3, num_discrete_codes)
            )
        if num_continuous_codes > 0:
            self.q_net['cont'] = torch.nn.Sequential(
                torch.nn.Linear(3 * h_feats, h_feats * 3),
                torch.nn.LeakyReLU(0.2),
                torch.nn.Linear(h_feats * 3, 2 * num_continuous_codes)  # Output mu and logvar
            )
        # Initialize parameters
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)

        # Add activation function for standard deviation
        self.softplus = torch.nn.Softplus()

        self.activation = torch.nn.LeakyReLU()
        self.in_feats = in_feats
        self.num_discrete_codes = num_discrete_codes
        self.num_continuous_codes = num_continuous_codes

    def forward(self, g, node_index, temperature=0.1):
        h = self.activation(self.conv1(g, g.ndata['feat']))
        h = self.activation(self.conv2(g, h))
        h = torch.cat((h.sum(0), h.max(0).values, h[node_index]))

        # Initialize discrete and continuous latent variables
        c_disc, c_cont = None, None
        h_norm = F.normalize(h, dim=-1)

        latent_params = self.latent_encoder(h_norm)

        # Revised latent code generation (key modification)
        if self.num_discrete_codes > 0:
            c_disc_logits = latent_params[:self.num_discrete_codes]
            c_disc = F.gumbel_softmax(c_disc_logits, tau=temperature, hard=True)

        if self.num_continuous_codes > 0:
            c_cont_logits = latent_params[self.num_discrete_codes:]
            c_cont_mu = c_cont_logits[:self.num_continuous_codes]
            c_cont_logvar = torch.clamp(
                latent_params[self.num_discrete_codes + self.num_continuous_codes:],
                min=-20, max=20
            )
            q_cont_sigma = torch.exp(0.5 * c_cont_logvar) + 1e-6
            c_cont = c_cont_mu + torch.randn_like(c_cont_logvar) * q_cont_sigma

        noise = torch.randn(self.num_continuous_codes + self.num_discrete_codes).to(h.device)
        # Concatenate latent variables
        latent_code = []
        if self.num_discrete_codes > 0:
            latent_code.append(c_disc)
        if self.num_continuous_codes > 0:
            latent_code.append(c_cont)
        latent_code = torch.cat(latent_code, dim=-1) if latent_code else torch.tensor([]).to(h.device)

        # Concatenate latent variables with node embeddings
        input_to_generator = torch.cat([h_norm, latent_code, noise], dim=-1) if latent_code.numel() > 0 else h

        # Generate feature distribution
        feature_dist = self.generator(input_to_generator)

        if self.discrete_feat:
            feature_dist = torch.sigmoid(feature_dist)
            dist = BernoulliStraightThrough(probs=feature_dist)
            feat = dist.rsample()
            log_prob = dist.log_prob(feat).mean()
            feat = F.normalize(feat, dim=0)

            return feat, feat.mean(), log_prob, c_disc, c_cont, h  # Additionally return c_disc, c_cont
        else:
            # Generate features
            mu = feature_dist[:self.in_feats]
            sigma = torch.nn.functional.softplus(feature_dist[self.in_feats:]) + 1e-6
            dist = torch.distributions.Normal(mu, sigma)
            feat = dist.sample()
            log_prob = dist.log_prob(feat).mean()
            return feat, [mu, sigma], log_prob, c_disc, c_cont, h  # Additionally return c_disc, c_cont

    def infer_latent_codes(self, generated_feat):
        """Revised latent code inference"""
        q_disc_logits, q_cont_mu, q_cont_sigma = None, None, None

        # Discrete code inference
        if self.num_discrete_codes > 0:
            q_disc_logits = self.q_net['disc'](generated_feat)

        # Continuous code inference
        if self.num_continuous_codes > 0:
            cont_params = self.q_net['cont'](generated_feat)
            q_cont_mu = cont_params[:self.num_continuous_codes]
            q_cont_logvar = cont_params[self.num_continuous_codes:]
            q_cont_sigma = torch.exp(0.5 * q_cont_logvar)  # More stable calculation method

        return q_disc_logits, q_cont_mu, q_cont_sigma


class Edge_Sampler(torch.nn.Module):
    def __init__(self, in_feats, h_feats, alpha_n=1000000):
        super(Edge_Sampler, self).__init__()
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both')
        self.conv2 = dgl.nn.GraphConv(h_feats, h_feats, norm='both')
        self.regressor = torch.nn.Linear(in_feats + h_feats * 2, 1)
        self.activation = torch.nn.LeakyReLU()
        self.alpha_n = alpha_n

    def forward(self, g, node_index, edge_set):
        num_candidate_dst = g.number_of_nodes() - 1 - len(edge_set)
        # Fix the nested list issue with the mask
        mask = [i for i in range(g.number_of_nodes() - 1) if i not in edge_set]
        node_neighbors = g.predecessors(node_index)[:-1]
        node_neighbors_mask = torch.zeros(g.number_of_nodes() - 1)
        node_neighbors_mask[node_neighbors] = self.alpha_n
        node_neighbors_mask = node_neighbors_mask[mask].to(g.device)

        sampled_feature = g.ndata['feat'][-1].expand((num_candidate_dst, -1))

        h = self.activation(self.conv1(g, g.ndata['feat']))
        h = self.activation(self.conv2(g, h))
        target_node_embedding = h[node_index].expand((num_candidate_dst, -1))
        candidate_dst_h = h[mask]
        h = torch.cat((candidate_dst_h, sampled_feature, target_node_embedding), dim=1)
        feature_dist = self.regressor(h).squeeze() + node_neighbors_mask
        feature_dist = F.softmax(feature_dist, dim=0)
        dist = torch.distributions.OneHotCategorical(probs=feature_dist)
        sample = dist.sample()
        log_prob = dist.log_prob(sample)
        sample_ = torch.zeros(g.number_of_nodes() - 1).to(g.device)
        sample_[mask] = sample
        return sample_, log_prob


class Discriminator(torch.nn.Module):
    def __init__(self, nfeat, nhid, nclass, loss_type, d_type,
                 num_discrete=5, num_continuous=15):
        super().__init__()
        self.d_type = d_type
        self.loss_type = loss_type
        self.num_discrete = num_discrete
        self.num_continuous = num_continuous

        # Initialize shared convolutional layer based on d_type
        if d_type == 'gin':
            self.shared_conv = dgl.nn.GINConv(
                torch.nn.Sequential(
                    torch.nn.Linear(nfeat, nhid),
                    torch.nn.ReLU(),
                    torch.nn.Linear(nhid, nhid // 2),
                    torch.nn.ReLU()
                ),
                aggregator_type='sum'
            )
        elif d_type == 'gcn':
            self.shared_conv = dgl.nn.GraphConv(nfeat, nhid // 2)
        elif d_type == 'gat':
            self.shared_conv = dgl.nn.GATConv(
                nfeat, nhid // 4, num_heads=4,
                feat_drop=0., attn_drop=0., activation=F.elu
            )
        else:
            raise ValueError(f"Unsupported discriminator type: {d_type}")

        # Discriminator head
        if loss_type == 'lsgan':
            self.discriminator = torch.nn.Linear(
                nhid // 2 if d_type != 'gat' else nhid, 1
            )
        else:
            self.discriminator = torch.nn.Sequential(
                torch.nn.Linear(nhid // 2 if d_type != 'gat' else nhid, 1),
                torch.nn.Sigmoid() if loss_type == 'bce' else torch.nn.Identity()
            )

        # Q-Network for InfoGAN
        self.q_net = torch.nn.ModuleDict()
        if num_discrete > 0:
            self.q_net['disc'] = torch.nn.Sequential(
                torch.nn.Linear(nhid // 2 if d_type != 'gat' else nhid, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, num_discrete)
            )
        if num_continuous > 0:
            self.q_net['cont'] = torch.nn.Sequential(
                torch.nn.Linear(nhid // 2 if d_type != 'gat' else nhid, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, 2 * num_continuous)
            )

    def forward(self, g, feat):
        # Feature extraction
        if self.d_type == 'gat':
            h = self.shared_conv(g, feat)
            h = h.flatten(1)
        else:
            h = self.shared_conv(g, feat)

        # Global pooling
        if self.d_type == 'gat':
            h_pooled = h.mean(0)
        else:
            h_pooled = torch.mean(h, dim=0)

        # Discrimination result
        validity = self.discriminator(h_pooled)

        # Latent code prediction
        q_disc, q_cont = None, None
        if self.num_discrete > 0:
            q_disc = self.q_net['disc'](h_pooled)
        if self.num_continuous > 0:
            cont_params = self.q_net['cont'](h_pooled)
            q_cont_mu = cont_params[:self.num_continuous]
            q_cont_logvar = cont_params[self.num_continuous:]
            q_cont = (q_cont_mu, q_cont_logvar)

        return validity, q_disc, q_cont

    def adversarial_loss(self, validity, label):
        if self.loss_type == 'wasserstein':
            return -torch.mean(validity * label)
        elif self.loss_type == 'lsgan':
            return torch.mean((validity - label) ** 2)
        elif self.loss_type == 'bce':
            return F.binary_cross_entropy(validity, label)
        else:
            raise ValueError(f"Unsupported loss type: {self.loss_type}")


class Value_Predictor(torch.nn.Module):
    def __init__(self, in_feats, h_feats, n_class=7):
        super(Value_Predictor, self).__init__()
        self.gc1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both')
        self.gc2 = dgl.nn.GraphConv(h_feats, h_feats, norm='both')
        self.regressor = torch.nn.Linear(h_feats, n_class)
        self.projector = torch.nn.Linear(h_feats + n_class, n_class)
        self.activation = torch.nn.LeakyReLU()
        self.n_class = n_class

    def forward(self, g, node_index, label):
        g, node_index = dgl.khop_in_subgraph(g, node_index, 2)
        h1 = self.activation(self.gc1(g, g.ndata['feat']))
        h1 = self.activation(self.gc2(g, h1))
        logits = F.log_softmax(self.regressor(h1), dim=-1)
        h = torch.cat((h1[node_index], logits[node_index]), dim=-1)
        h = self.projector(h)
        return F.cross_entropy(h.reshape(1, self.n_class), label.reshape(1))


class BernoulliStraightThrough(torch.distributions.Bernoulli):
    has_rsample = True

    def rsample(self, sample_shape=torch.Size()):
        samples = self.sample(sample_shape)
        probs = self._param
        return samples + (probs - probs.detach())

def calculate_ot_feature_cost(injected_features, original_features_sample, device_to_use, reg_for_ot_calc=0.1):
    """
    Replace the original NumPy + ot.emd2 with a pure PyTorch Sinkhorn implementation to keep it differentiable.
    """
    if injected_features is None or injected_features.numel() == 0:
        return torch.tensor(0.0, device=device_to_use)
    if original_features_sample is None or original_features_sample.numel() == 0:
        return torch.tensor(0.0, device=device_to_use)

    X_inj = injected_features.to(device_to_use)
    X_orig = original_features_sample.to(device_to_use)

    n_inj = X_inj.shape[0]
    n_orig = X_orig.shape[0]
    if n_inj == 0 or n_orig == 0:
        return torch.tensor(0.0, device=device_to_use)

    # 1. Distance matrix M: squared Euclidean distance
    M = torch.cdist(X_inj, X_orig, p=2.0) ** 2  # [n_inj, n_orig]
    # 2. Construct uniform weights a, b
    a = torch.full((n_inj,), 1.0 / n_inj, device=device_to_use, dtype=X_inj.dtype)
    b = torch.full((n_orig,), 1.0 / n_orig, device=device_to_use, dtype=X_inj.dtype)

    # 3. Calculate Gibbs kernel K = exp(-M / ε)
    K = torch.exp(-M / reg_for_ot_calc)

    # 4. Initialize u, v
    u = torch.full((n_inj,), 1.0 / n_inj, device=device_to_use, dtype=X_inj.dtype)
    v = torch.full((n_orig,), 1.0 / n_orig, device=device_to_use, dtype=X_inj.dtype)

    # 5. Sinkhorn iterations
    num_iters = 50
    for _ in range(num_iters):
        u = a / (K @ v + 1e-8)
        v = b / (K.t() @ u + 1e-8)

    # 6. Calculate coupling matrix P = diag(u) @ K @ diag(v)
    U = u.unsqueeze(1)  # [n_inj, 1]
    V = v.unsqueeze(0)  # [1, n_orig]
    P = U * K * V  # [n_inj, n_orig]

    # 7. OT cost = sum(P * M)
    ot_cost = torch.sum(P * M)
    return ot_cost