# Actor_critic.py

import argparse
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import attack_utils as utils
import model
import copy
from tqdm import tqdm
import dgl
import pickle
import scipy as sp
import networkx as nx
import os
import evaluation_utils as eval_utils
import math

parser = argparse.ArgumentParser(description='JANUS Source Code')
parser.add_argument('--dataset', type=str, default='citeseer', help='dataset to attack')
parser.add_argument('--epoch', type=int, default=1000, help='number of epochs to train')

parser.add_argument('--khop_feat', type=int, default=1, help='order of subgraphs to generate nodes')
parser.add_argument('--khop_edge', type=int, default=0, help='order of subgraphs to wire node, 0 for full graph')

parser.add_argument('--hid_dim', type=int, default=128, help='hidden dimension')
parser.add_argument('--gamma', type=float, default=0.95, help='discount factor (default: 0.95)')

parser.add_argument('--node_budget', type=int, default=1, help='node budget per node')
parser.add_argument('--global_node_budget', type=int, default=0, help='Use a fixed global budget for node injection. If > 0, this overrides --node_budget. Default is 0 (disabled).')
parser.add_argument('--edge_budget', type=int, default=1, help='edge budget')

parser.add_argument('--patience', type=int, default=15, help='patience for early stopping')
parser.add_argument('--accumulation_step', type=int, default=1, help='step to update params')
parser.add_argument('--seed', type=int, default=666, help='random seed')
parser.add_argument('--device', type=int, default=0, help='device ID for GPU')
parser.add_argument('--save_dir', type=str, default='result', help='save dir for injected nodes and edges (e.g., ./result/test_model)')
parser.add_argument('--verbose', action='store_true')
parser.add_argument('--victim_model', type=str, default='gcn', help='model architecture of the victim model')
parser.add_argument('--repeat', type=int, default=5, help='number of runs')

parser.add_argument('--num_discrete_codes', type=int, default=3, help='Number of discrete codes for InfoGAN. If not set, it defaults to the number of classes in the dataset.')
parser.add_argument('--num_continuous_codes', type=int, default=15, help='number of continuous codes for InfoGAN')

parser.add_argument('--policy_loss_weight', type=float, default=1, help='Weight for policy loss')
parser.add_argument('--value_loss_weight', type=float, default=1, help='Weight for value loss')

parser.add_argument('--enable-evaluation', action='store_true', help='Enable all post-attack evaluation metrics (e.g., t-SNE, histograms, Laplacian smoothness, GraphPS, CAD).')

# infoGAN
parser.add_argument('--g_adv_loss_weight', type=float, default=1, help='Weight for GAN adversarial loss')
parser.add_argument('--q_loss_weight', type=float, default=0.1, help='Weight for Q loss')
parser.add_argument('--d_type', type=str, default='gin', choices=['gin', 'gcn', 'gat'], help='Discriminator architecture')
parser.add_argument('--loss_type', type=str, default='lsgan', choices=['wasserstein', 'lsgan', 'bce'], help='Adversarial loss type')

parser.add_argument('--ot_loss_weight', type=float, default=0.1, help='Weight for OT feature realism loss/penalty')
parser.add_argument('--ot_sample_size', type=int, default=16, help='Max number of neighbors to sample for OT calculation')
parser.add_argument('--ot_reg', type=float, default=3, help='Regularization for Sinkhorn OT calculation (if Sinkhorn used)')
parser.add_argument('--ot_hop', type=int, default=1, help='Hops of neighbors to consider for OT cost calculation, includes target node.')

# --- Loading checkpoint  ---
parser.add_argument('--load_checkpoint', type=str, default="result/test_model/pubmed_gcn_n1_e1_mr91.00_checkpoint.pt", help='Path to a checkpoint file to load for attack-only mode.')

# --- largest connected component of the graph ---
parser.add_argument('--use_lcc', type=str, default=False, help='Enable to use only the largest connected component of the graph')
args = parser.parse_args()

device = 'cuda:{}'.format(str(args.device))
hid_dim = args.hid_dim
k_hop_feat = args.khop_feat
k_hop_edge = args.khop_edge
epochs = args.epoch
discount_factor = args.gamma
node_budget = args.node_budget
accumulation_step = args.accumulation_step
patience = args.patience

utils.setup_seed(args.seed)


def calculate_kl(q_disc_logits, q_cont_mu, q_cont_sigma, c_disc, c_cont):

    kl_loss = torch.tensor(0.0).to(q_disc_logits.device)

    # 1. Discrete latent code loss (this part remains unchanged)
    if args.num_discrete_codes > 0:
        # c_disc is one-hot encoded, we get its class index as the label
        disc_labels = torch.argmax(c_disc, dim=-1)
        # Calculate cross-entropy loss to encourage the Q network to predict the correct discrete code
        disc_loss = F.cross_entropy(q_disc_logits, disc_labels)
        kl_loss += disc_loss

    # 2. Continuous latent code loss (this is the core modification)
    if args.num_continuous_codes > 0:
        # Ensure all necessary tensors exist
        if c_cont is None or q_cont_mu is None or q_cont_sigma is None:
            # This should not happen in the normal flow, but serves as a safety check
            pass
        else:
            # We need to calculate the Negative Log-Likelihood (NLL) of observing the actually used c_cont
            # in the Gaussian distribution N(q_cont_mu, q_cont_sigma^2) parameterized by the Q network.
            # NLL for Gaussian is: 0.5 * log(2*pi*σ^2) + 0.5 * ((x - μ)/σ)^2
            # The constant 0.5 * log(2*pi) can be ignored during optimization.

            # a. Calculate log(σ_q^2), which is the log variance
            # Since q_cont_sigma is the standard deviation, log(σ_q^2) = 2 * log(σ_q)
            # For numerical stability, add a small epsilon to q_cont_sigma before taking the log
            q_cont_logvar = 2 * torch.log(q_cont_sigma.clamp(min=1e-8))

            # b. Calculate the first part of NLL: 0.5 * ((c_cont - μ_q) / σ_q)^2
            # We use c_cont.detach() because we don't want gradients to flow to the generator's sampling process of c_cont
            term1 = 0.5 * torch.pow((c_cont.detach() - q_cont_mu) / q_cont_sigma, 2)

            # c. Calculate the second part of NLL: 0.5 * log(σ_q^2)
            term2 = 0.5 * q_cont_logvar

            # Sum the two parts to get the NLL for each dimension, then sum over all dimensions,
            # and finally take the mean over the batch (in this project, batch size is usually 1)
            cont_loss = (term1 + term2).sum(dim=-1).mean()
            kl_loss += cont_loss

    return kl_loss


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


def finish_episode(step, accumulation_step, avg_ot_cost):
    """
    After completing an episode, calculate the RL loss and update the generator's parameters.
    """
    global action_buffer, reward_buffer, optimizer_G, discriminator, graph

    R = 0
    policy_losses = []
    value_losses = []
    returns = []

    # Calculate discounted cumulative rewards
    for r in reward_buffer[::-1]:
        R = r + discount_factor * R
        returns.insert(0, R)
    returns = torch.tensor(returns).to(device)
    ep_reward = returns.sum().item()

    # Normalize returns
    if len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std() + np.finfo(np.float32).eps.item())

    # Construct policy loss and value loss
    for (log_prob, value, c_disc, c_cont, h), R_val in zip(action_buffer, returns):
        advantage = R_val - value.item()
        policy_losses.append(-log_prob * advantage)
        value_losses.append(F.smooth_l1_loss(value.squeeze(), R_val.squeeze()))

    policy_loss = torch.stack(policy_losses).sum()
    value_loss = torch.stack(value_losses).sum()

    # Generator's adversarial loss
    fake_validity, fake_q_disc, fake_q_cont = discriminator(graph, graph.ndata['feat'])
    if args.loss_type == 'lsgan':
        g_adv_loss = torch.mean((fake_validity - 1.0) ** 2)
    elif args.loss_type == 'bce':
        g_adv_loss = F.binary_cross_entropy(fake_validity, torch.ones_like(fake_validity))
    elif args.loss_type == 'wasserstein':
        g_adv_loss = -fake_validity.mean()
    else:
        g_adv_loss = -fake_validity.mean()

    # Q network's loss
    if fake_q_cont is not None:
        q_cont_mu, q_cont_logvar = fake_q_cont
        q_cont_sigma = torch.exp(0.5 * q_cont_logvar)
    else:
        q_cont_mu = q_cont_sigma = None

    q_loss = calculate_kl(
        q_disc_logits=fake_q_disc,
        q_cont_mu=q_cont_mu,
        q_cont_sigma=q_cont_sigma,
        c_disc=c_disc.detach(),
        c_cont=c_cont.detach()
    )

    # Total loss = policy_loss + value_loss + g_adv_loss + q_loss + OT loss
    loss = (args.policy_loss_weight * policy_loss +
            args.value_loss_weight * value_loss +
            args.g_adv_loss_weight * g_adv_loss +
            args.q_loss_weight * q_loss +
            args.ot_loss_weight * avg_ot_cost)

    loss.backward()

    # Gradient accumulation update
    if step % accumulation_step == 0:
        optimizer_G.step()
        step = 0
        optimizer_G.zero_grad()

    # Clear buffers
    del action_buffer, reward_buffer
    return step, ep_reward


# Main Training Loop

if args.load_checkpoint:
    if args.repeat > 1:
        print("Info: Checkpoint loading detected for evaluation. Forcing '--repeat' to 1.")
    args.repeat = 1
# Main Training Loop
final_accs = []
for rep in range(args.repeat):
    print(f'Currently running at {rep + 1} round')
    env = utils.GraphEnv(args.dataset, hid_dim, device, args.victim_model)
    utils.setup_seed(args.seed + rep)
    if args.global_node_budget > 0:
        num_targets = len(env.test_idx)
        if num_targets > 0:
            # Calculate the minimum budget per node to meet the total budget (rounding up)
            calculated_budget = math.ceil(args.global_node_budget / num_targets)

    node_generator = model.Node_Generator(
        env.feature_dim, hid_dim * 2, env.discrete_feat,
        args.num_discrete_codes, args.num_continuous_codes
    ).to(device)
    edge_sampler = model.Edge_Sampler(env.feature_dim, hid_dim * 2).to(device)
    value_predictor = model.Value_Predictor(env.feature_dim, hid_dim * 2, env.n_class).to(device)
    # --- Added logic: decide whether to train or attack based on the --load_checkpoint parameter ---
    if args.load_checkpoint:
        # ******************************************************
        # * (Attack-Only Mode)                                 *
        # ******************************************************
        print(f"--- Loading checkpoint from {args.load_checkpoint} for attack-only mode ---")
        best_model_state = None
        # 1. Loading model
        checkpoint = torch.load(args.load_checkpoint, map_location=device)
        node_generator.load_state_dict(checkpoint['node_generator'])
        edge_sampler.load_state_dict(checkpoint['edge_sampler'])
        value_predictor.load_state_dict(checkpoint['value_predictor'])

        # 2. Set to evaluation mode
        node_generator.eval()
        edge_sampler.eval()
        value_predictor.eval()
        solution = {}
        total_success = 0
        shuffled_indices = np.random.permutation(np.arange(len(env.test_idx)))
        pbar = tqdm(env.test_idx[shuffled_indices])

        # 3. Perform attack (no gradients needed)
        with torch.no_grad():
            for node_index in pbar:
                graph = copy.deepcopy(env.g)
                node_index_tensor = node_index.to(device)
                success = False

                # <--- Added: initialize buffers to record a single attack ---
                node_attribute_buffer = []
                link_buffer = []

                for _ in range(node_budget):  # node_budget loop
                    sg, idx = dgl.khop_in_subgraph(graph, node_index_tensor.item(), k_hop_feat)
                    feature, _, _, _, _, _ = node_generator(sg, idx.item())

                    # <--- Added: record injected node information ---
                    node_attribute_buffer.append(feature.detach().cpu())
                    link_buffer.append([node_index_tensor.item()])

                    previous_graph = graph.clone()
                    graph = utils.inject_node(graph, feature)
                    graph = utils.wire_edge(graph, node_index_tensor)
                    edge_set = [node_index_tensor]
                    dst = node_index_tensor  # Initial target

                    for i in range(1, args.edge_budget):  # edge_budget loop
                        edge_dist, _ = edge_sampler(graph, node_index_tensor, edge_set)
                        dst = (edge_dist == 1).nonzero(as_tuple=True)[0][0]
                        graph = utils.wire_edge(graph, dst)
                        edge_set.append(dst)

                    # <--- Added: record connected edge information ---
                    link_buffer[-1].append(dst.item())

                    # Check if the attack was successful
                    _, current_success = env.get_reward(node_index_tensor, previous_graph, graph)
                    if current_success:
                        success = True
                        break

                if success:
                    total_success += 1
                    # <--- Added: if attack is successful, store the plan in the solution dictionary ---
                    solution[node_index.item()] = {
                        'node_feat': torch.stack(node_attribute_buffer),
                        'edges': link_buffer
                    }

                current_acc = (len(env.test_idx) - total_success) * 100 / env.total_test_nodes
                pbar.set_description(
                    f'Attacking... Acc: {current_acc:.2f}% '
                    f'({len(env.test_idx) - total_success}/{env.total_test_nodes})'
                )

        final_accs.append(current_acc)
        best_solution = solution  # <--- Added: assign the collected solution to best_solution
        print(f"\nAttack finished. Final Accuracy: {current_acc:.2f}%")
        print(f"Misclassification Rate: {100.0 - current_acc:.2f}%")
    else:
        optimizer_G = optim.Adam(
            list(node_generator.parameters()) +
            list(edge_sampler.parameters()) +
            list(value_predictor.parameters()),
            lr=1e-4
        )

        discriminator = model.Discriminator(
            nfeat=env.feature_dim,
            nhid=hid_dim,
            nclass=1,
            loss_type=args.loss_type,
            d_type=args.d_type,
            num_discrete=args.num_discrete_codes,
            num_continuous=args.num_continuous_codes
        ).to(device)
        optimizer_D = optim.Adam(discriminator.parameters(), lr=1e-5, betas=(0.5, 0.999))

        print('======= Budget Overview =======')
        print(f'Dataset: {args.dataset}')
        if args.global_node_budget > 0:
            print(f'Global Node Budget: {args.global_node_budget}')
            print(
                f"the per-node budget is being automatically adjusted from {args.node_budget} to {calculated_budget}.")
        else:
            print(f'Node Budget per Target: {args.node_budget:.1f}')
        print(f'Edge Budget: {args.edge_budget:.1f}')
        print(f'Victim Model: {args.victim_model}')
        print(f'OT Realism Hops (ot_hop): {args.ot_hop}')
        print(f'OT Max Sample Size (ot_sample_size): {args.ot_sample_size}')
        print('InfoGAN Discrete Codes: {}'.format(args.num_discrete_codes))
        print('InfoGAN Continuous Codes: {}'.format(args.num_continuous_codes))
        print('Discriminator Type: {}'.format(args.d_type))
        print('Adversarial Loss Type: {}'.format(args.loss_type))
        print('===============================')
        lowerest_acc = 100.0
        cnt = 0
        best_solution = None
        best_model_state = None

        for e in range(epochs):
            total_nodes_injected = 0
            budget_exhausted = False

            total_success = 0
            step = 0
            accumulated_ep_reward = 0.0
            iters = 0
            solution = {}

            shuffled_indices = np.random.permutation(np.arange(len(env.test_idx)))
            pbar = tqdm(env.test_idx[shuffled_indices]) if not args.verbose else env.test_idx[shuffled_indices]

            for node_index in pbar:
                if args.global_node_budget > 0 and budget_exhausted:
                    break

                _, ot_comparison_nodes = dgl.khop_in_subgraph(env.g, node_index.item(), k=args.ot_hop)

                if ot_comparison_nodes.numel() > args.ot_sample_size:
                    perm = torch.randperm(ot_comparison_nodes.numel(), device=ot_comparison_nodes.device)
                    ot_comparison_nodes = ot_comparison_nodes[perm[:args.ot_sample_size]]

                if hasattr(env, 'g_original_clean_features') and env.g_original_clean_features is not None:
                    base_features_for_ot = env.g_original_clean_features[ot_comparison_nodes].to(device)
                else:
                    base_features_for_ot = env.g.ndata['feat'][ot_comparison_nodes].to(device)

                graph = copy.deepcopy(env.g)
                node_index_tensor = node_index.to(device)

                if args.khop_edge != 0:
                    graph, node_index_khop = dgl.khop_in_subgraph(graph, node_index_tensor, args.khop_edge)
                    node_index_tensor = node_index_khop[0] if node_index_khop.numel() > 0 else torch.tensor([0],
                                                                                                            device=device)

                ot_cost_list = []
                action_buffer = []
                reward_buffer = []

                step += 1
                iters += 1
                node_attribute_buffer = []
                link_buffer = []

                for _ in range(node_budget):
                    # node_generator observes the subgraph of the potentially modified `graph`
                    sg, idx = dgl.khop_in_subgraph(graph, node_index_tensor.item(), k_hop_feat)
                    feature, num_feat, action_log_prob, c_disc, c_cont, h = node_generator(sg, idx.item())

                    # --- Use pre-calculated baseline features for OT cost calculation ---
                    feature_for_ot_calc = feature.unsqueeze(0) if feature.ndim == 1 else feature
                    current_ot_cost_step_val = calculate_ot_feature_cost(
                        feature_for_ot_calc,
                        base_features_for_ot,  # Use pre-computed and sampled features
                        device,
                        args.ot_reg
                    )
                    ot_cost_list.append(current_ot_cost_step_val)
                    # --- End of OT Cost calculation ---

                    if e > 0:
                        node_attribute_buffer.append(feature.detach().cpu())
                        link_buffer.append([node_index_tensor.item()])

                    # Start injecting nodes and edges
                    for i in range(args.edge_budget):
                        original_graph = graph.clone()
                        if i == 0:
                            # First injection: inject a node and connect one edge
                            previous_graph = graph.clone()
                            graph = utils.inject_node(graph, feature)
                            # --- Add new code here ---
                            # If using global budget mode, increment counter and check if budget is reached
                            if args.global_node_budget > 0:
                                total_nodes_injected += 1
                                if total_nodes_injected >= args.global_node_budget:
                                    budget_exhausted = True
                                    print(f"\nGlobal node budget of {args.global_node_budget} reached during training.")
                            graph = utils.wire_edge(graph, node_index_tensor)
                            edge_set = [node_index_tensor]

                            # Discriminator update
                            optimizer_D.zero_grad()
                            real_validity, _, _ = discriminator(original_graph, original_graph.ndata['feat'])
                            fake_validity, fake_q_disc, fake_q_cont = discriminator(graph, graph.ndata['feat'])

                            real_loss = discriminator.adversarial_loss(real_validity, torch.ones_like(real_validity))
                            fake_loss = discriminator.adversarial_loss(fake_validity, torch.zeros_like(fake_validity))

                            if fake_q_cont is not None:
                                q_cont_mu, q_cont_logvar = fake_q_cont
                                q_cont_sigma = torch.exp(0.5 * q_cont_logvar)
                            else:
                                q_cont_mu = q_cont_sigma = None

                            q_loss = calculate_kl(
                                q_disc_logits=fake_q_disc,
                                q_cont_mu=q_cont_mu,
                                q_cont_sigma=q_cont_sigma,
                                c_disc=c_disc.detach(),
                                c_cont=c_cont.detach()
                            )
                            d_loss = (real_loss + fake_loss) / 2 + 0.5 * q_loss
                            d_loss.backward(retain_graph=True)
                            optimizer_D.step()

                            # Calculate reward and state value
                            reward, success = env.get_reward(node_index_tensor, previous_graph, graph)
                            reward_buffer.append(reward)
                            state_value = value_predictor(graph, node_index_tensor,
                                                          graph.ndata['label'][node_index_tensor])
                            action_buffer.append([action_log_prob, state_value, c_disc, c_cont, h])
                            dst = node_index_tensor

                        else:
                            # Subsequent edge connections
                            edge_dist, edge_log_prob = edge_sampler(graph, node_index_tensor, edge_set)
                            state_value = value_predictor(graph, node_index_tensor,
                                                          graph.ndata['label'][node_index_tensor])
                            action_buffer.append([edge_log_prob, state_value, c_disc, c_cont, h])

                            previous_graph = graph.clone()
                            dst = (edge_dist == 1).nonzero(as_tuple=True)[0][0]
                            graph = utils.wire_edge(graph, dst)
                            reward, success = env.get_reward(node_index_tensor, previous_graph, graph)
                            reward_buffer.append(reward)
                            edge_set.append(dst)

                            # Discriminator update
                            optimizer_D.zero_grad()
                            real_validity, _, _ = discriminator(original_graph, original_graph.ndata['feat'])
                            fake_validity, fake_q_disc, fake_q_cont = discriminator(graph, graph.ndata['feat'])

                            real_loss = discriminator.adversarial_loss(real_validity, torch.ones_like(real_validity))
                            fake_loss = discriminator.adversarial_loss(fake_validity, torch.zeros_like(fake_validity))

                            if fake_q_cont is not None:
                                q_cont_mu, q_cont_logvar = fake_q_cont
                                q_cont_sigma = torch.exp(0.5 * q_cont_logvar)
                            else:
                                q_cont_mu = q_cont_sigma = None

                            q_loss = calculate_kl(
                                q_disc_logits=fake_q_disc,
                                q_cont_mu=q_cont_mu,
                                q_cont_sigma=q_cont_sigma,
                                c_disc=c_disc.detach(),
                                c_cont=c_cont.detach()
                            )
                            d_loss = (real_loss + fake_loss) / 2 + 0.5 * q_loss
                            d_loss.backward(retain_graph=True)
                            optimizer_D.step()

                        if e > 0:
                            link_buffer[-1].append(dst.item())
                        if len(edge_set) + 1 == graph.number_of_nodes():
                            break
                        if success:
                            break
                    if args.global_node_budget > 0 and budget_exhausted:
                        break
                    if success:
                        total_success += 1
                        break

                # Record success or failure
                if success and e > 0:
                    solution[node_index.item()] = {
                        'node_feat': torch.stack(node_attribute_buffer),
                        'edges': link_buffer
                    }
                else:
                    pass

                # Calculate and pass the average OT cost to finish_episode
                avg_ot_cost = torch.stack(ot_cost_list).mean() if ot_cost_list else torch.tensor(0.0, device=device)
                step, ep_reward = finish_episode(step, accumulation_step, avg_ot_cost)
                accumulated_ep_reward += ep_reward

                current_acc = (len(env.test_idx) - total_success) * 100 / env.total_test_nodes if len(
                    env.test_idx) > 0 else 0.0

                if not args.verbose:
                    pbar.set_description(
                        f'Epoch: {e + 1}, Acc: {current_acc:.2f} '
                        f'({len(env.test_idx) - total_success}/{env.total_test_nodes}), '
                        f'Reward: {accumulated_ep_reward / iters:.2f}'
                    )

            # Early stopping and saving the best model state
            if e > 0:
                if current_acc < lowerest_acc:
                    lowerest_acc = current_acc
                    cnt = 0
                    best_solution = solution
                    best_model_state = {
                        'node_generator': node_generator.state_dict(),
                        'edge_sampler': edge_sampler.state_dict(),
                        'value_predictor': value_predictor.state_dict()
                    }
                else:
                    cnt += 1

            if cnt >= patience:
                print(f'Early Stopping. Current Accuracy is {lowerest_acc:.2f}.')

                # --- Core modification: check save_dir and save all files ---
                if args.save_dir:
                    os.makedirs(args.save_dir, exist_ok=True)
                    misclassification_rate = 100.0 - lowerest_acc
                    budget_str = f'gn{args.global_node_budget}' if args.global_node_budget > 0 else f'n{args.node_budget}'

                    if args.global_node_budget > 0:
                        print(
                            'Info: Skipping file saving (.pt and .pickle) in multi-node (global budget) mode as requested.')
                    else:

                        if best_model_state:
                            checkpoint_path = f'{args.save_dir}/{args.dataset}_{args.victim_model}_{budget_str}_e{args.edge_budget}_mr{misclassification_rate:.2f}_checkpoint.pt'
                            torch.save(best_model_state, checkpoint_path)
                            print(f'Best model state saved to {checkpoint_path}')

                        # if not args.verbose and best_solution:
                        #     pickle_path = f'{args.save_dir}/{args.dataset}_{budget_str}_e{args.edge_budget}_mr{misclassification_rate:.2f}.pickle'
                        #     print(f'Solution saved to {pickle_path}')
                        #     with open(pickle_path, 'wb') as handle:
                        #         pickle.dump(best_solution, handle, protocol=pickle.HIGHEST_PROTOCOL)

                final_accs.append(lowerest_acc)
                break

                final_accs.append(lowerest_acc)
                break

        if not (cnt >= patience):
            final_accs.append(lowerest_acc)

if not final_accs:
    final_accs.append(0.0)

# Evaluation and result output
if args.enable_evaluation and best_solution is not None:
    if best_model_state:
        node_generator.load_state_dict(best_model_state['node_generator'])
        edge_sampler.load_state_dict(best_model_state['edge_sampler'])
        value_predictor.load_state_dict(best_model_state['value_predictor'])

    final_emb = env.g.ndata['feat']
    num_added = len(best_solution)
    final_adj = env.g.adjacency_matrix().to_dense()
    final_feat = env.g.ndata['feat']
    all_emb_list = [final_emb]
    inj_idx = list(best_solution.keys())

    g_cpu = env.g.cpu()
    G = g_cpu.to_networkx().to_undirected()
    closeness_centralities = nx.closeness_centrality(G)

    original_closeness = []
    new_closeness = []
    all_nodes = set(G.nodes())
    inj_idx_set = set(inj_idx)
    original_nodes = all_nodes - inj_idx_set

    for node in original_nodes:
        original_closeness.append(closeness_centralities[node])
    for node in inj_idx:
        if node in closeness_centralities:
            new_closeness.append(closeness_centralities[node])
    os.makedirs('evaluation_results_final', exist_ok=True)
    save_prefix = os.path.join('evaluation_results_final', f"{args.dataset}_{args.victim_model}")
    eval_utils.evaluate_all(
        args,
        final_emb=final_emb,
        num_added=num_added,
        final_adj=final_adj,
        final_feat=final_feat,
        all_emb_list=all_emb_list,
        inj_idx=inj_idx,
        closeness_list=original_closeness,
        new_closeness=new_closeness,
        save_file_prefix=save_prefix
    )

print('Dataset: {} Victim Model: {}, Average ACC: {:.2f}, STD: {:.2f}, Misclassification Rate: {:.2f}%'.format(
    args.dataset, args.victim_model,
    np.nanmean(final_accs),
    np.nanstd(final_accs),
    100.0 - np.nanmean(final_accs)

))

