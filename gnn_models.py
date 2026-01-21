import torch
import dgl
import torch.nn.functional as F
import copy


class GCN(torch.nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(GCN, self).__init__()
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both')
        self.conv2 = dgl.nn.GraphConv(h_feats, num_classes, norm='both')

    def forward(self, g, in_feat):
        h = self.conv1(g, in_feat)
        h = F.relu(h)
        h = self.conv2(g, h)
        return h

    def train(self, g, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        best_val_acc = 0
        best_test_acc = 0

        features = g.ndata['feat']
        labels = g.ndata['label']
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']
        test_idx = None
        best_model = None
        for e in range(1000):
            logits = model(g, features)
            pred = logits.argmax(1)
            loss = F.cross_entropy(logits[train_mask], labels[train_mask])
            train_acc = (pred[train_mask] == labels[train_mask]).float().mean()
            val_acc = (pred[val_mask] == labels[val_mask]).float().mean()
            test_acc = (pred[test_mask] == labels[test_mask]).float().mean()

            if best_val_acc < val_acc:
                best_model = copy.deepcopy(model)
                best_val_acc = val_acc
                best_test_acc = test_acc
                test_idx = test_mask.nonzero(as_tuple=True)[0][
                    (pred[test_mask] == labels[test_mask]).nonzero(as_tuple=True)[0]]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(
            f'Victim model has validation accuracy: {best_val_acc.item() * 100:.2f}, testing accuracy: {best_test_acc.item() * 100:.2f}')
        return best_model, test_idx


class SGC(torch.nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(SGC, self).__init__()
        self.conv = dgl.nn.SGConv(in_feats, num_classes, k=2)

    def forward(self, g, in_feat):
        h = self.conv(g, in_feat)
        return h

    def train(self, g, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        best_val_acc = 0
        best_test_acc = 0

        features = g.ndata['feat']
        labels = g.ndata['label']
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']
        test_idx = None
        best_model = None
        for e in range(1000):
            logits = model(g, features)
            pred = logits.argmax(1)
            loss = F.cross_entropy(logits[train_mask], labels[train_mask])
            train_acc = (pred[train_mask] == labels[train_mask]).float().mean()
            val_acc = (pred[val_mask] == labels[val_mask]).float().mean()
            test_acc = (pred[test_mask] == labels[test_mask]).float().mean()

            if best_val_acc < val_acc:
                best_model = copy.deepcopy(model)
                best_val_acc = val_acc
                best_test_acc = test_acc
                test_idx = test_mask.nonzero(as_tuple=True)[0][
                    (pred[test_mask] == labels[test_mask]).nonzero(as_tuple=True)[0]]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(
            f'Victim model has validation accuracy: {best_val_acc.item() * 100:.2f}, testing accuracy: {best_test_acc.item() * 100:.2f}')
        return best_model, test_idx


class APPNP(torch.nn.Module):
    def __init__(self, in_feats, h_feats, num_classes):
        super(APPNP, self).__init__()
        self.mlp = torch.nn.Linear(in_feats, num_classes)
        self.conv = dgl.nn.APPNPConv(k=3, alpha=0.5)

    def forward(self, g, in_feat):
        in_feat = self.mlp(in_feat)
        h = self.conv(g, in_feat)
        return h

    def train(self, g, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        best_val_acc = 0
        best_test_acc = 0

        features = g.ndata['feat']
        labels = g.ndata['label']
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']
        test_idx = None
        best_model = None
        for e in range(1000):
            logits = model(g, features)
            pred = logits.argmax(1)
            loss = F.cross_entropy(logits[train_mask], labels[train_mask])
            train_acc = (pred[train_mask] == labels[train_mask]).float().mean()
            val_acc = (pred[val_mask] == labels[val_mask]).float().mean()
            test_acc = (pred[test_mask] == labels[test_mask]).float().mean()

            if best_val_acc < val_acc:
                best_model = copy.deepcopy(model)
                best_val_acc = val_acc
                best_test_acc = test_acc
                test_idx = test_mask.nonzero(as_tuple=True)[0][
                    (pred[test_mask] == labels[test_mask]).nonzero(as_tuple=True)[0]]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(
            f'Victim model has validation accuracy: {best_val_acc.item() * 100:.2f}, testing accuracy: {best_test_acc.item() * 100:.2f}')
        return best_model, test_idx


class GAT(torch.nn.Module):
    def __init__(self, in_size, hid_size, out_size, heads=[4, 4]):
        super().__init__()
        self.gat_layers = torch.nn.ModuleList()
        self.gat_layers.append(
            dgl.nn.GATConv(in_size, hid_size, heads[0], feat_drop=0., attn_drop=0., activation=F.elu))
        self.gat_layers.append(
            dgl.nn.GATConv(hid_size * heads[0], out_size, heads[1], feat_drop=0., attn_drop=0., activation=None))

    def forward(self, g, inputs):
        h = inputs
        for i, layer in enumerate(self.gat_layers):
            h = layer(g, h)
            if i == 1:  # last layer
                h = h.mean(1)
            else:  # other layer(s)
                h = h.flatten(1)
        return h

    def train(self, g, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        best_val_acc = 0
        best_test_acc = 0

        features = g.ndata['feat']
        labels = g.ndata['label']
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']
        test_idx = None
        best_model = None
        for e in range(1000):
            logits = model(g, features)
            pred = logits.argmax(1)
            loss = F.cross_entropy(logits[train_mask], labels[train_mask])
            train_acc = (pred[train_mask] == labels[train_mask]).float().mean()
            val_acc = (pred[val_mask] == labels[val_mask]).float().mean()
            test_acc = (pred[test_mask] == labels[test_mask]).float().mean()

            if best_val_acc < val_acc:
                best_model = copy.deepcopy(model)
                best_val_acc = val_acc
                best_test_acc = test_acc
                test_idx = test_mask.nonzero(as_tuple=True)[0][
                    (pred[test_mask] == labels[test_mask]).nonzero(as_tuple=True)[0]]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(
            f'Victim model has validation accuracy: {best_val_acc.item() * 100:.2f}, testing accuracy: {best_test_acc.item() * 100:.2f}')
        return best_model, test_idx

class GCNGuard(torch.nn.Module):
    def __init__(self, in_size, hid_size, out_size, n_layers=2, dropout=0.5, layer_norm=True):
        """
        A correct DGL implementation of GCNGuard.
        """
        super(GCNGuard, self).__init__()
        self.dropout = dropout

        # --- Core of GCNGuard: Attention Mechanism ---
        # A simple fully connected layer to learn an attention score from node features
        self.attention_mlp = torch.nn.Linear(in_size, 1)

        # --- GCN model backbone ---
        self.layers = torch.nn.ModuleList()
        # Input layer
        self.layers.append(dgl.nn.GraphConv(in_size, hid_size, activation=None))
        if layer_norm:
            self.layers.append(torch.nn.LayerNorm(hid_size))
        # Hidden layers
        for _ in range(n_layers - 2):
            self.layers.append(dgl.nn.GraphConv(hid_size, hid_size, activation=None))
            if layer_norm:
                self.layers.append(torch.nn.LayerNorm(hid_size))
        # Output layer
        self.layers.append(dgl.nn.GraphConv(hid_size, out_size))

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize network parameters."""
        # Initialize attention layer
        torch.nn.init.xavier_uniform_(self.attention_mlp.weight, gain=1.414)
        torch.nn.init.zeros_(self.attention_mlp.bias)
        # Initialize GCN layers
        for layer in self.layers:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()

    def forward(self, g, inputs):
        """
        Forward pass for GCNGuard.
        """
        # DGL recommends using local_scope when you don't want to modify the original graph
        with g.local_scope():
            # 1. Calculate the raw attention scores for each node
            attn_scores = self.attention_mlp(inputs)
            # 2. Normalize the scores to weights between (0, 1) using sigmoid
            g.ndata['attn'] = torch.sigmoid(attn_scores)

            # 3. Propagate the node's attention weight to all its outgoing edges
            # For each edge, copy the 'attn' feature of the source node (u)
            # to the edge's 'edge_weight' feature.
            g.apply_edges(dgl.function.copy_u('attn', 'edge_weight'))
            edge_weights = g.edata['edge_weight']

            # 4. Pass through the GCN layers with edge weights
            h = inputs
            for i, layer in enumerate(self.layers):
                if isinstance(layer, torch.nn.LayerNorm):
                    h = layer(h)
                elif isinstance(layer, dgl.nn.GraphConv):
                    # Pass the computed edge weights during GCN aggregation
                    h = layer(g, h, edge_weight=edge_weights)
                    # Apply activation and dropout (except for the last layer)
                    is_last_gcn_layer = (i == len(self.layers) - 1) or \
                                        (i == len(self.layers) - 2 and isinstance(self.layers[i + 1],
                                                                                  torch.nn.LayerNorm))

                    if not is_last_gcn_layer:
                        h = F.relu(h)
                        h = F.dropout(h, p=self.dropout, training=self.training)
            return h

    def train(self, g, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        best_val_acc = 0
        best_test_acc = 0

        features = g.ndata['feat']
        labels = g.ndata['label']
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']
        test_idx = None
        best_model = None

        for e in range(1000):
            logits = model(g, features)
            pred = logits.argmax(1)
            loss = F.cross_entropy(logits[train_mask], labels[train_mask])
            train_acc = (pred[train_mask] == labels[train_mask]).float().mean()
            val_acc = (pred[val_mask] == labels[val_mask]).float().mean()
            test_acc = (pred[test_mask] == labels[test_mask]).float().mean()

            if best_val_acc < val_acc:
                best_model = copy.deepcopy(model)
                best_val_acc = val_acc
                best_test_acc = test_acc
                test_idx = test_mask.nonzero(as_tuple=True)[0][
                    (pred[test_mask] == labels[test_mask]).nonzero(as_tuple=True)[0]]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(
            f'Victim model has validation accuracy: {best_val_acc.item() * 100:.2f}, testing accuracy: {best_test_acc.item() * 100:.2f}')
        return best_model, test_idx



class FLAGGCN(torch.nn.Module):
    def __init__(self, in_feats, h_feats, num_classes, perturb_steps=3, step_size=1e-3):
        super(FLAGGCN, self).__init__()
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both')
        self.conv2 = dgl.nn.GraphConv(h_feats, num_classes, norm='both')
        self.perturb_steps = perturb_steps
        self.step_size = step_size

    def forward(self, g, in_feat, perturb=None):
        x = in_feat + perturb if perturb is not None else in_feat
        h = self.conv1(g, x)
        h = F.relu(h)
        h = self.conv2(g, h)
        return h

    def train(self, g, model):
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        best_val_acc = 0
        best_test_acc = 0

        features = g.ndata['feat']
        labels = g.ndata['label']
        train_mask = g.ndata['train_mask']
        val_mask = g.ndata['val_mask']
        test_mask = g.ndata['test_mask']

        test_idx = None
        best_model = None

        for e in range(1000):
            # === FLAG perturbation generation logic ===
            perturb = torch.zeros_like(features, requires_grad=True)
            for _ in range(self.perturb_steps):
                logits = model(g, features, perturb)
                loss_inner = F.cross_entropy(logits[train_mask], labels[train_mask])
                grad, = torch.autograd.grad(loss_inner, perturb, retain_graph=False)
                perturb = (perturb + self.step_size * torch.sign(grad)).detach_()
                perturb.requires_grad_()

            # === Calculate the main loss using the perturbed features ===
            logits = model(g, features, perturb)
            loss = F.cross_entropy(logits[train_mask], labels[train_mask])

            pred = logits.argmax(1)
            train_acc = (pred[train_mask] == labels[train_mask]).float().mean()
            val_acc = (pred[val_mask] == labels[val_mask]).float().mean()
            test_acc = (pred[test_mask] == labels[test_mask]).float().mean()

            if best_val_acc < val_acc:
                best_model = copy.deepcopy(model)
                best_val_acc = val_acc
                best_test_acc = test_acc
                test_idx = test_mask.nonzero(as_tuple=True)[0][
                    (pred[test_mask] == labels[test_mask]).nonzero(as_tuple=True)[0]]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(
            f'[FLAGGCN] Victim model has validation accuracy: {best_val_acc.item() * 100:.2f}%, testing accuracy: {best_test_acc.item() * 100:.2f}%')

        return best_model, test_idx