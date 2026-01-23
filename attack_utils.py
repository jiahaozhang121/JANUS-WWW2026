import numpy as np
import torch
import dgl
import torch.nn.functional as F
import scipy.sparse as sp
import random
from gnn_models import GCN, GAT, SGC, APPNP, GCNGuard, FLAGGCN
import math


class GraphEnv(object):
    def __init__(self, dataset, hid_dim, device, backbone='gcn', use_lcc=False):
        if dataset == 'ogbproducts':
            self.g = load_npz('ogbproducts')
            self.discrete_feat = False
        elif dataset == 'cora':
            self.g = dgl.data.CoraGraphDataset(verbose=False)[0]
            self.discrete_feat = True
        elif dataset == 'cora_ml':
            self.g = load_npz('cora_ml')
            self.discrete_feat = False
        elif dataset == 'citeseer':
            self.g = dgl.data.CiteseerGraphDataset(verbose=False)[0]
            self.discrete_feat = True
        elif dataset == 'pubmed':
            self.g = dgl.data.PubmedGraphDataset(verbose=False)[0]
            self.discrete_feat = False
        elif dataset == 'wiki_cs':
            self.g = dgl.data.WikiCSDataset(verbose=False)[0]
            self.discrete_feat = False
        elif dataset == 'co_photo':
            self.g = dgl.data.AmazonCoBuyPhotoDataset(verbose=False)[0]
            self.discrete_feat = True
        elif dataset == 'uai':

            # 1. Load graph, features, and labels from uai.npz
            data = np.load('datasets/uai.npz', allow_pickle=True)

            adj = data['adj_matrix'].item()
            feat = data['node_attr'].item()
            labels = data['node_label'].astype(np.int64)

            # Create the graph on the CPU and perform structural transformations
            src, dst = adj.nonzero()
            g = dgl.graph((src, dst))
            g = dgl.to_bidirected(g)

            # Load features and labels into the graph
            g.ndata['feat'] = torch.tensor(feat.toarray(), dtype=torch.float32)
            g.ndata['label'] = torch.tensor(labels, dtype=torch.long)

            split_data = np.load('datasets/uai_split.npy', allow_pickle=True).item()
            # split_data = split_data.item() # Extract the actual dictionary
            train_idx = split_data['train']
            val_idx = split_data['val']
            test_idx = split_data['test']

            # 3. Create masks based on the loaded indices
            n = labels.shape[0]
            train_mask = torch.zeros(n, dtype=torch.bool)
            val_mask = torch.zeros(n, dtype=torch.bool)
            test_mask = torch.zeros(n, dtype=torch.bool)

            train_mask[train_idx] = True
            val_mask[val_idx] = True
            test_mask[test_idx] = True

            g.ndata['train_mask'] = train_mask
            g.ndata['val_mask'] = val_mask
            g.ndata['test_mask'] = test_mask

            self.g = g
            self.discrete_feat = True


        else:
            raise Exception('Dataset not implemented Error.')

        if use_lcc:
            print("Info: Using the largest connected component.")
            adj_matrix = self.g.adjacency_matrix(scipy_fmt="csr")
            nodes_to_keep = largest_connected_components(adj_matrix, n_components=1)
            sub_g = self.g.subgraph(nodes_to_keep, relabel_nodes=True)
            sub_g.ndata['feat'] = self.g.ndata['feat'][nodes_to_keep]
            sub_g.ndata['label'] = self.g.ndata['label'][nodes_to_keep]
            if 'train_mask' in self.g.ndata:
                sub_g.ndata['train_mask'] = self.g.ndata['train_mask'][nodes_to_keep]
            if 'val_mask' in self.g.ndata:
                sub_g.ndata['val_mask'] = self.g.ndata['val_mask'][nodes_to_keep]
            if 'test_mask' in self.g.ndata:
                sub_g.ndata['test_mask'] = self.g.ndata['test_mask'][nodes_to_keep]

            self.g = sub_g

            print(f"Info: The largest connected component has {self.g.num_nodes()} nodes.")

        self.g.ndata['feat'] = F.normalize(self.g.ndata['feat'])

        if 'train_mask' not in self.g.ndata:
            train_mask, val_mask, test_mask = cross_validation_gen(self.g.ndata['label'])
            self.g.ndata['train_mask'], self.g.ndata['val_mask'], self.g.ndata['test_mask'] = \
                train_mask[:, 0], val_mask[:, 0], test_mask[:, 0]
        elif dataset == 'wiki_cs':
            self.g.ndata['train_mask'], self.g.ndata['val_mask'], self.g.ndata['test_mask'] = \
                self.g.ndata['train_mask'][:, 0].bool(), self.g.ndata['val_mask'][:, 0].bool(), self.g.ndata[
                    'test_mask'].bool()

        self.n_class = self.g.ndata['label'].max().item() + 1
        self.feature_dim = self.g.ndata['feat'].shape[1]
        self.degree = self.g.in_degrees().float().mean().ceil().item()
        self.g = dgl.add_self_loop(self.g).to(device)
        self.device = device
        if backbone == 'gcn':
            victim_model = GCN(self.g.ndata['feat'].shape[1], hid_dim, self.n_class).to(device)
        elif backbone == 'gat':
            victim_model = GAT(self.g.ndata['feat'].shape[1], hid_dim, self.n_class).to(device)
        elif backbone == 'sgc':
            victim_model = SGC(self.g.ndata['feat'].shape[1], hid_dim, self.n_class).to(device)
        elif backbone == 'appnp':
            victim_model = APPNP(self.g.ndata['feat'].shape[1], hid_dim, self.n_class).to(device)
        elif backbone == 'gcnguard':
            victim_model = GCNGuard(self.g.ndata['feat'].shape[1], hid_dim, self.n_class).to(device)
        elif backbone == 'flaggcn':
            victim_model = FLAGGCN(self.g.ndata['feat'].shape[1], hid_dim, self.n_class).to(device)
        else:
            raise Exception('Model not implemented err.')

        self.victim_model, self.test_idx = victim_model.train(self.g, victim_model)
        self.total_test_nodes = self.g.ndata['test_mask'].sum().item()
        self.feature_budget = (self.g.ndata['feat'] > 0).float().sum(1).mean() if self.discrete_feat else self.g.ndata[
            'feat'].sum(1).mean()
        self.mu = self.g.ndata['feat'].mean(0)
        self.sigma = self.g.ndata['feat'].std(0)

    def get_loss(self, g, node_index):
        with torch.no_grad():
            logit = self.victim_model(g, g.ndata['feat'])[node_index]
        logit = logit.reshape(1, -1)
        return F.cross_entropy(logit, g.ndata['label'][node_index].reshape(1)).item(), \
            logit.max(1)[1].item() != g.ndata['label'][node_index].item()

    def get_reward(self, node_index, previous_g, current_g):
        with torch.no_grad():
            current_loss, success = self.get_loss(current_g, node_index)
            previous_loss = self.get_loss(previous_g, node_index)[0]
            if success:
                return current_loss - previous_loss + 10, success
            else:
                return current_loss - previous_loss, success


def inject_node(g, feat):
    nid = g.num_nodes()
    g = dgl.add_nodes(g, 1, {'feat': feat.reshape(1, -1)})
    g = dgl.add_edges(g, nid, nid)
    return g


def wire_edge(g, dst):
    g = dgl.add_edges(g, torch.tensor([dst, g.number_of_nodes() - 1]).to(g.device), \
                      torch.tensor([g.number_of_nodes() - 1, dst]).to(g.device))
    return g

def load_npz(dataset):
    if dataset == 'reddit':
        dataset = '12k_reddit'
    elif dataset == 'ogbproducts':
        dataset = '10k_ogbproducts'
    elif dataset == 'cora_ml':
        dataset = 'cora_ml'
    else:
        raise Exception('Not implemented err.')

    file_name = 'datasets/{}.npz'.format(dataset)
    with np.load(file_name) as loader:
        loader = dict(loader)
        adj_matrix = sp.csr_matrix((loader['adj_data'], loader['adj_indices'],
                                    loader['adj_indptr']), shape=loader['adj_shape'])

        if 'attr_data' in loader:
            attr_matrix = sp.csr_matrix((loader['attr_data'], loader['attr_indices'],
                                         loader['attr_indptr']), shape=loader['attr_shape'])
        else:
            attr_matrix = None

        labels = loader.get('labels')
    g = dgl.DGLGraph(adj_matrix.nonzero())
    g.ndata['feat'] = torch.tensor(attr_matrix.todense()).float()
    split = np.load('datasets/{}_split.npy'.format(dataset), allow_pickle=True).item()
    train_mask = split['train']
    val_mask = split['val']
    test_mask = split['test']
    temp = torch.zeros(g.number_of_nodes(), dtype=torch.bool)
    temp[train_mask] = True
    g.ndata['train_mask'] = temp
    temp = torch.zeros(g.number_of_nodes(), dtype=torch.bool)
    temp[val_mask] = True
    g.ndata['val_mask'] = temp
    temp = torch.zeros(g.number_of_nodes(), dtype=torch.bool)
    temp[test_mask] = True
    g.ndata['test_mask'] = temp

    g.ndata['label'] = torch.tensor(labels)
    return g

def setup_seed(seed):
    # Base libraries
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # For GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


from scipy.sparse.csgraph import connected_components


def largest_connected_components(adj, n_components=1):
    _, component_indices = connected_components(adj)
    component_sizes = np.bincount(component_indices)
    components_to_keep = np.argsort(component_sizes)[::-1][:n_components]  # reverse order to sort descending
    nodes_to_keep = [
        idx for (idx, component) in enumerate(component_indices) if component in components_to_keep

    ]
    print("Selecting {0} largest connected components".format(n_components))
    return nodes_to_keep