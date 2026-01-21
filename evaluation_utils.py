# evaluation_utils.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances
import torch.nn.functional as F
import scipy as sp
from scipy import linalg  # Ensure linalg is imported for GraphFD
import seaborn as sns  # For beautifying histograms
import dgl  # Import dgl to handle DGLGraph objects
import os
from pyod.models.iforest import IForest
from pyod.models.hbos import HBOS
from pyod.models.pca import PCA as PYOD_PCA
from pyod.models.copod import COPOD
from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import roc_auc_score

# --- Constants and Helper Functions ---
eps = np.finfo(np.float32).eps.item()


def tsne_vis(emb, n_injnode, fig_save_file, inj_idx=None, title_suffix="", perplexity_val=30.0):
    """
    A unified t-SNE visualization function that combines the original style from the main function
    and the requirement to minimize whitespace.
    """
    if emb is None:
        print("Error (tsne_vis): Embedding data not provided.")
        return

    # Ensure data is in NumPy format
    if isinstance(emb, torch.Tensor):
        emb_np = emb.detach().cpu().numpy()
    else:
        emb_np = np.array(emb)

    if np.isnan(emb_np).any() or np.isinf(emb_np).any():
        print("Error (tsne_vis): Embedding contains NaN or Inf values.")
        return

    if emb_np.shape[0] < 2:
        print("Warning (tsne_vis): Fewer than 2 data points, cannot perform t-SNE.")
        return

    num_total_nodes = emb_np.shape[0]
    is_injected = np.zeros(num_total_nodes, dtype=bool)

    # Determine injected nodes (n_injnode is the number of injected nodes)
    if not (0 <= n_injnode <= num_total_nodes):
        print(f"Error (tsne_vis): Number of injected nodes ({n_injnode}) is invalid.")
        return
    if n_injnode > 0:
        if inj_idx is not None:
            # Prioritize using indices
            try:
                is_injected[np.array(inj_idx, dtype=int).ravel()] = True
            except IndexError:
                is_injected[-n_injnode:] = True  # Fallback if indices are invalid
        else:
            is_injected[-n_injnode:] = True  # Default to the last n nodes being injected

    original_indices = np.where(~is_injected)[0]
    injected_indices = np.where(is_injected)[0]

    # Set t-SNE parameters and execute
    effective_perplexity = min(float(perplexity_val), max(1.0, emb_np.shape[0] - 1.0))

    try:
        tsne = TSNE(n_components=2, random_state=42, perplexity=effective_perplexity,
                    n_iter=1000, init='pca', learning_rate='auto', n_jobs=-1)
        X_tsne = tsne.fit_transform(emb_np)

        # --- Core modification: Apply the original plotting style from the main function ---
        fig, ax = plt.subplots(figsize=(8, 8))  # Square canvas

        # Plot original nodes (main style: default blue, alpha=0.3, s=30)
        if len(original_indices) > 0:
            ax.scatter(X_tsne[original_indices, 0], X_tsne[original_indices, 1],
                       alpha=0.3, edgecolors='white', linewidths=0.8, s=30, label='Original Nodes')

        # Plot injected nodes (main style: red, 'x' marker, alpha=0.7, s=40)
        if len(injected_indices) > 0:
            ax.scatter(X_tsne[injected_indices, 0], X_tsne[injected_indices, 1],
                       alpha=0.7, marker='x', c='red', linewidths=3, s=40, label='Injected Nodes')

        ax.legend(fontsize=15)

        # --- Core modification: Remove all borders and ticks to maximize reduction of whitespace ---
        ax.set_xticks([])
        ax.set_yticks([])
        # ax.spines['top'].set_visible(False)
        # ax.spines['right'].set_visible(False)
        # ax.spines['bottom'].set_visible(False)
        # ax.spines['left'].set_visible(False)

        # Save the figure (key: bbox_inches='tight' and pad_inches=0 for automatic cropping of whitespace)
        save_filepath = f"{fig_save_file}_tsne.pdf"
        fig.savefig(fname=save_filepath, format="pdf", bbox_inches='tight', pad_inches=0.05)
        print(f"Info (tsne_vis): t-SNE visualization saved to {save_filepath}")
        plt.close(fig)

    except Exception as e:
        print(f"Error (tsne_vis): An error occurred during execution or saving: {e}")

def pca_vis(emb, n_injnode, fig_save_file, original_node_labels=None, inj_idx=None, title_suffix=""):
    if emb is None: print("Error (pca_vis): Embedding data not provided."); return
    print(f"Info (pca_vis): Running PCA visualization {title_suffix}...")
    if isinstance(emb, torch.Tensor):
        emb_np = emb.detach().cpu().numpy()
    else:
        emb_np = np.array(emb)

    if np.isnan(emb_np).any() or np.isinf(emb_np).any(): print("Error (pca_vis): Embedding contains NaN/Inf."); return
    if emb_np.shape[0] < 2: print("Warning (pca_vis): Fewer than 2 data points."); return

    num_total_nodes = emb_np.shape[0]
    is_injected = np.zeros(num_total_nodes, dtype=bool)
    actual_n_injnode = 0
    if inj_idx is not None:
        try:
            inj_idx_np = np.array(inj_idx, dtype=int).ravel()
            valid_mask = (inj_idx_np >= 0) & (inj_idx_np < num_total_nodes)
            valid_inj_idx = inj_idx_np[valid_mask]
            if len(valid_inj_idx) > 0: is_injected[valid_inj_idx] = True
            actual_n_injnode = len(valid_inj_idx)
        except Exception as e_idx:
            print(f"Error (pca_vis): Error processing inj_idx: {e_idx}. Falling back to n_injnode.")
            if not (0 <= n_injnode <= num_total_nodes): print(f"Error (pca_vis): n_injnode ({n_injnode}) is invalid."); return
            if n_injnode > 0: is_injected[-n_injnode:] = True
            actual_n_injnode = n_injnode
    else:
        if not (0 <= n_injnode <= num_total_nodes): print(f"Error (pca_vis): n_injnode ({n_injnode}) is invalid."); return
        if n_injnode > 0: is_injected[-n_injnode:] = True
        actual_n_injnode = n_injnode

    original_indices = np.where(~is_injected)[0]
    injected_indices = np.where(is_injected)[0]

    if len(original_indices) == 0 and actual_n_injnode == 0: print("Warning (pca_vis): No nodes to plot."); return

    # Maintain the more robust PCA fitting logic from the new version
    fit_data_for_pca = emb_np[original_indices] if len(original_indices) >= 2 else emb_np
    if fit_data_for_pca.shape[0] < 2:
        print("Warning (pca_vis): Fewer than 2 data points to fit PCA, trying with all data.");
        if emb_np.shape[0] < 2: print("Warning (pca_vis): Total data points also less than 2, cannot perform PCA."); return
        fit_data_for_pca = emb_np
    try:
        pca = PCA(n_components=2, random_state=42)
        pca.fit(fit_data_for_pca)
        X_pca = pca.transform(emb_np)

        # --- Style alignment 1: Canvas size ---
        fig = plt.figure(figsize=(8, 8))

        # Plot injected nodes
        if actual_n_injnode > 0 and len(injected_indices) > 0:
            # --- Style alignment 2: Injected node style ---
            plt.scatter(X_pca[injected_indices, 0], X_pca[injected_indices, 1],
                        alpha=0.7, edgecolors='white', marker='x', c='red', linewidths=3, s=30, label='Injected nodes')

        # Plot original nodes
        if len(original_indices) > 0:
            # --- Style alignment 3: Original node style ---
            plt.scatter(X_pca[original_indices, 0], X_pca[original_indices, 1],
                        alpha=0.3, edgecolors='white', linewidths=0.8, s=20, label='Original nodes')

        # --- Style alignment 4: Legend style ---
        plt.legend(fontsize=25)

        # --- Style alignment 5: File saving logic ---
        save_filename = fig_save_file.replace('.pdf', '') + title_suffix.replace(' ', '_') + "_pca.pdf"  # Add "_pca"
        fig.savefig(fname=save_filename, format="pdf")
        print(f"Info (pca_vis): PCA visualization saved to {save_filename}")

        # --- Style alignment 6: Show plot ---
        plt.show()
        plt.close(fig)

    except Exception as e:
        print(f"Error (pca_vis): An error occurred during execution or saving: {e}")

# --- Modified histogram visualization (using Seaborn for better aesthetics) ---
def hist_vis(struc_orig, struc_inj, fig_save_file, attribute_name="Node Attribute", title_suffix=""):
    if struc_orig is None and struc_inj is None:
        print(f"Error (hist_vis): Neither original nor injected node data provided for {attribute_name}.")
        return
    print(f"Info (hist_vis): Generating distribution plot for {attribute_name} {title_suffix}...")
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 7))
    data_plotted = False

    if struc_orig is not None:
        struc_orig_np = np.array(struc_orig)
        struc_orig_np = struc_orig_np[np.isfinite(struc_orig_np)]
        if len(struc_orig_np) > 0:
            sns.histplot(struc_orig_np, bins='auto', alpha=0.6, label='Original nodes',
                         color='royalblue', stat="density", kde=True, ax=ax,
                         line_kws={'linewidth': 2, 'alpha': 0.7}, element="step")
            data_plotted = True
        else:
            print(f"Warning (hist_vis): No valid original node {attribute_name} data.")
    if struc_inj is not None:
        struc_inj_np = np.array(struc_inj)
        struc_inj_np = struc_inj_np[np.isfinite(struc_inj_np)]
        if len(struc_inj_np) > 0:
            sns.histplot(struc_inj_np, bins='auto', alpha=0.6, label='Injected nodes',
                         color='orangered', stat="density", kde=True, ax=ax,
                         line_kws={'linewidth': 2, 'alpha': 0.7}, element="step")
            data_plotted = True
        else:
            print(f"Warning (hist_vis): No valid injected node {attribute_name} data.")

    if not data_plotted:
        print(f"Warning (hist_vis): No valid {attribute_name} data to plot.");
        plt.close(fig);
        plt.style.use('default');
        return
    try:
        ax.set_xlabel(attribute_name, fontsize=14, labelpad=10)
        ax.set_ylabel("Density", fontsize=14, labelpad=10)
        ax.legend(fontsize=12, frameon=True, shadow=False)
        ax.tick_params(axis='both', which='major', labelsize=11)
        ax.set_title(f"Distribution of {attribute_name} {title_suffix}", fontsize=16, pad=12)
        fig.patch.set_facecolor('white');
        ax.set_facecolor('#f9f9f9')
        plt.tight_layout(pad=0.8)
        safe_attr_name = attribute_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        safe_title_suffix = title_suffix.replace(' ', '_').replace('(', '').replace(')', '')
        save_filepath = f"{fig_save_file}_{safe_attr_name}_dist{safe_title_suffix}.pdf"
        fig.savefig(fname=save_filepath, format="pdf", bbox_inches='tight')
        print(f"Info (hist_vis): {attribute_name} distribution plot saved to {save_filepath}")
        plt.close(fig)
    except Exception as e:
        print(f"Error (hist_vis): An error occurred while plotting or saving {attribute_name} distribution: {e}")
    finally:
        plt.style.use('default')  # Ensure default style is restored

# --- CAD (Closest Attribute Distance) (Your implementation is mostly OK, slightly enhanced) ---
def closest_attr(attr_matrix, n_orig, n_inj, normalization=None, inj_idx=None):
    if attr_matrix is None:
        print("Error (closest_attr): Attribute matrix not provided.");
        return None
    print("Info (Additional Evaluation): Calculating Closest Attribute Distance (CAD)...")
    try:
        if isinstance(attr_matrix, torch.Tensor):
            attr_np = attr_matrix.detach().cpu().numpy()
        elif isinstance(attr_matrix, sp.spmatrix):
            attr_np = attr_matrix.toarray()
        else:
            attr_np = np.array(attr_matrix)

        if np.isnan(attr_np).any() or np.isinf(attr_np).any():
            print("Error (closest_attr): Attribute matrix contains NaN/Inf.");
            return None

        num_total_nodes = attr_np.shape[0]
        actual_n_inj = 0;
        original_node_features = np.array([]);
        injected_node_features = np.array([])

        if inj_idx is not None:
            inj_idx_np = np.array(inj_idx, dtype=int).ravel()
            valid_mask_inj = (inj_idx_np >= 0) & (inj_idx_np < num_total_nodes)
            valid_inj_idx = inj_idx_np[valid_mask_inj]
            if len(valid_inj_idx) != len(inj_idx_np): print(f"Warning (closest_attr): inj_idx contains invalid indices.")

            is_injected_map = np.zeros(num_total_nodes, dtype=bool)
            if len(valid_inj_idx) > 0: is_injected_map[valid_inj_idx] = True

            orig_indices = np.where(~is_injected_map)[0]
            injected_node_features = attr_np[valid_inj_idx] if len(valid_inj_idx) > 0 else np.array([])
            original_node_features = attr_np[orig_indices] if len(orig_indices) > 0 else np.array([])
            actual_n_inj = injected_node_features.shape[0]
        else:  # Fallback
            if not (n_orig >= 0 and n_inj >= 0 and n_orig + n_inj == num_total_nodes):  # Allow n_orig or n_inj to be 0
                print(
                    f"Error (closest_attr): n_orig ({n_orig}), n_inj ({n_inj}) do not match total nodes ({num_total_nodes}) or are invalid.")
                return None
            original_node_features = attr_np[:n_orig]
            injected_node_features = attr_np[-n_inj:] if n_inj > 0 else np.array([])
            actual_n_inj = n_inj

        if actual_n_inj == 0 or original_node_features.shape[0] == 0:
            print("Warning (closest_attr): Not enough original or injected nodes for CAD calculation.");
            return 0.0

        inj_to_orig_dis = euclidean_distances(injected_node_features, original_node_features)
        min_dis_per_inj = inj_to_orig_dis.min(axis=1)
        min_dis_mean = min_dis_per_inj.mean()
        normalized_min_dis = min_dis_mean
        if normalization is not None:
            if isinstance(normalization, (int, float)) and normalization != 0:
                normalized_min_dis = min_dis_mean / normalization  # Usually divided by a norm
            else:
                print("Warning (closest_attr): Normalization is invalid or zero, using original mean distance.")
        print(f'   >>> CAD: {normalized_min_dis:.5f}')
        return normalized_min_dis
    except Exception as e:
        print(f"Error (closest_attr): An error occurred during calculation: {e}"); return None


# --- Laplacian Smoothness (Rayleigh Quotient) (Your implementation, slightly enhanced) ---
def rayleigh_quotient(adj, emb_matrix, normalization=None):
    if adj is None or emb_matrix is None: print("Error (rayleigh_quotient): Input not provided."); return None
    print("Info (Additional Evaluation): Calculating Laplacian Smoothness (Rayleigh Quotient)...")
    try:
        if isinstance(adj, dgl.DGLGraph):
            adj_scipy = adj.adjacency_matrix(scipy_fmt="csr")
        elif isinstance(adj, torch.Tensor):
            adj_scipy = sp.sparse.csr_matrix(adj.detach().cpu().numpy())
        elif not isinstance(adj, sp.spmatrix):
            adj_scipy = sp.sparse.csr_matrix(np.array(adj))
        else:
            adj_scipy = adj.tocsr()

        if isinstance(emb_matrix, torch.Tensor):
            emb_np = emb_matrix.detach().cpu().numpy()
        else:
            emb_np = np.array(emb_matrix)

        adj_np = adj_scipy.toarray()
        if adj_np.shape[0] != adj_np.shape[1] or adj_np.shape[0] != emb_np.shape[0]:
            print(f"Error (rayleigh_quotient): Dimension mismatch - Adj: {adj_np.shape}, Emb: {emb_np.shape}");
            return None
        if np.isnan(adj_np).any() or np.isinf(adj_np).any() or \
                np.isnan(emb_np).any() or np.isinf(emb_np).any():
            print("Error (rayleigh_quotient): Input contains NaN/Inf.");
            return None
        if emb_np.shape[0] == 0: print("Warning (rayleigh_quotient): Embedding matrix is empty."); return 0.0

        degree_vec = np.array(adj_scipy.sum(axis=1)).flatten()
        degree_matrix = sp.sparse.diags(degree_vec)
        L = degree_matrix - adj_scipy  # Use sparse Laplacian

        # Calculate the trace of X^T * L * X, then divide by the trace of X^T * X (one form)
        # Or calculate the Rayleigh quotient for each dimension and average
        if emb_np.ndim == 1: emb_np = emb_np.reshape(-1, 1)  # Ensure it's 2D

        numerator = np.trace(emb_np.T @ L @ emb_np)
        denominator = np.trace(emb_np.T @ emb_np)  # Or emb_np.T @ Degree_Matrix @ emb_np

        if abs(denominator) < 1e-9:
            print("Warning (rayleigh_quotient): Denominator is close to zero, returning 0.")
            return 0.0

        rq_overall = numerator / denominator

        print(f'   >>> Laplacian Smoothness (Rayleigh Quotient - trace form): {rq_overall:.5f}')
        return rq_overall

    except Exception as e:
        print(f"Error (rayleigh_quotient): An error occurred during calculation: {e}"); return None


# --- New: Smoothness (Aligned with CANA paper) ---
def calculate_smoothness(adj, attr_matrix, node_indices=None):
    if adj is None or attr_matrix is None: print("Error (calculate_smoothness): Input not provided."); return None, []
    print("Info (Additional Evaluation): Calculating Smoothness...")
    try:
        if isinstance(attr_matrix, torch.Tensor):
            attr_np = attr_matrix.detach().cpu().numpy()
        else:
            attr_np = np.array(attr_matrix)
        if np.isnan(attr_np).any() or np.isinf(attr_np).any(): print(
            "Error (calculate_smoothness): Attribute matrix contains NaN/Inf."); return None, []

        if isinstance(adj, dgl.DGLGraph):
            adj_scipy = adj.adjacency_matrix(scipy_fmt="csr")
        elif isinstance(adj, torch.Tensor):
            adj_scipy = sp.sparse.csr_matrix(adj.detach().cpu().numpy()) if not adj.is_sparse else \
                sp.sparse.csr_matrix(
                    (adj.values().cpu().numpy(), adj.col_indices().cpu().numpy(), adj.crow_indices().cpu().numpy()),
                    shape=adj.shape) if adj.layout == torch.sparse_csr else \
                    sp.sparse.csc_matrix(
                        (adj.values().cpu().numpy(), (adj.indices()[0].cpu().numpy(), adj.indices()[1].cpu().numpy())),
                        shape=adj.shape).tocsr()
        elif not isinstance(adj, sp.spmatrix):
            adj_scipy = sp.sparse.csr_matrix(np.array(adj))
        else:
            adj_scipy = adj.tocsr()

        if adj_scipy.shape[0] != attr_np.shape[0]: print(f"Error (calculate_smoothness): Dimension mismatch."); return None, []

        indices_to_calc = np.arange(attr_np.shape[0]) if node_indices is None else np.array(node_indices,
                                                                                            dtype=int).ravel()
        if np.any(indices_to_calc >= attr_np.shape[0]) or np.any(indices_to_calc < 0) or len(indices_to_calc) == 0:
            print("Warning (calculate_smoothness): node_indices are invalid or empty.");
            return 0.0, []

        smoothness_values = []
        for i in indices_to_calc:
            _, neighbors = adj_scipy[i].nonzero()
            if len(neighbors) == 0: smoothness_values.append(0.0); continue
            node_attr_i = attr_np[i]
            neighbor_attrs_i = attr_np[neighbors]
            if neighbor_attrs_i.shape[0] > 0:
                distances = euclidean_distances(node_attr_i.reshape(1, -1), neighbor_attrs_i)
                smoothness_values.append(distances.mean())
            else:
                smoothness_values.append(0.0)

        mean_smoothness = np.mean(smoothness_values) if smoothness_values else 0.0
        print(f'   >>> Smoothness (avg attr dist between node and neighbors): {mean_smoothness:.5f}')
        return mean_smoothness, smoothness_values
    except Exception as e:
        print(f"Error (calculate_smoothness): An error occurred during calculation: {e}"); import traceback; traceback.print_exc(); return None, []


def calculate_graphps(inj_idx, all_emb_list, verbose=True):
    """
    Calculates the perceptual similarity (GraphPS) between injected nodes.
    Uses multi-layer embeddings to compute the average L2 distance.
    """
    if inj_idx is None or not all_emb_list or any(e is None for e in all_emb_list):
        print("Error (calculate_graphps): Injected node indices or embedding list not provided or invalid.")
        return None

    if not isinstance(inj_idx, torch.Tensor):
        inj_idx_tensor = torch.tensor(inj_idx, dtype=torch.long)
    else:
        inj_idx_tensor = inj_idx.long().squeeze()
        if inj_idx_tensor.dim() == 0: inj_idx_tensor = inj_idx_tensor.unsqueeze(0)

    n_injnode = len(inj_idx_tensor)
    if n_injnode < 2:
        print("Warning (calculate_graphps): Fewer than 2 injected nodes, cannot calculate GraphPS.")
        return torch.tensor(0.0) # Return 0

    print("Info (Additional Evaluation): Calculating GraphPS...")
    try:
        # Determine device
        device = all_emb_list[0].device if isinstance(all_emb_list[0], torch.Tensor) else 'cpu'
        inj_idx_tensor = inj_idx_tensor.to(device)
        graphps_mx_sum = torch.zeros((n_injnode, n_injnode), device=device)
        num_valid_layers = 0

        for layer_emb in all_emb_list:
            if layer_emb is None: continue
            if layer_emb.shape[0] <= inj_idx_tensor.max().item():
                 print(f"Error (calculate_graphps): Injected index ({inj_idx_tensor.max().item()}) exceeds embedding layer dimension ({layer_emb.shape[0]}).")
                 return None

            emb = layer_emb.detach().to(device)[inj_idx_tensor].float() # Extract and ensure it's on the device

            if torch.isnan(emb).any() or torch.isinf(emb).any():
                 print("Warning (calculate_graphps): Embedding contains NaN or Inf values, skipping this layer.")
                 continue

            norm_emb = F.normalize(emb, p=2, dim=1) # L2 normalization
            # Calculate Euclidean distance matrix (using PyTorch's cdist)
            layer_dist_matrix = torch.cdist(norm_emb, norm_emb, p=2)
            graphps_mx_sum += layer_dist_matrix
            num_valid_layers += 1

        if num_valid_layers == 0:
             print("Warning (calculate_graphps): No valid embedding layers for calculation.")
             return torch.tensor(0.0).to(device)

        graphps_mx_avg = graphps_mx_sum / num_valid_layers
        graphps_triu = torch.triu(graphps_mx_avg, diagonal=1) # Take the upper triangle (excluding the diagonal)
        num_pairs = n_injnode * (n_injnode - 1) / 2.0
        graphps_mean = graphps_triu.sum() / num_pairs if num_pairs > 0 else torch.tensor(0.0, device=device)

        if verbose:
            # Note: this print statement is part of the additional evaluation and will be output normally
            print(f'   >>> GraphPS value (avg dist between injected nodes): {graphps_mean.item():.5f}')

        return graphps_mean # Return a positive value (average distance)

    except Exception as e:
        print(f"Error (calculate_graphps): An error occurred during calculation: {e}")
        return None



def evaluate_pyod_detectability(attr_matrix, n_orig, n_inj, inj_idx=None):
    """
    Evaluates the detectability of injected nodes using five specified PyOD models.
    """

    print("Info (Additional Evaluation): Calculating Node Detectability (PyOD - 5 Models)...")
    try:
        if isinstance(attr_matrix, torch.Tensor):
            attr_np = attr_matrix.detach().cpu().numpy()
        elif isinstance(attr_matrix, sp.spmatrix):
            attr_np = attr_matrix.toarray()
        else:
            attr_np = np.array(attr_matrix)

        num_total_nodes = attr_np.shape[0]

        # Create labels: 0 for original nodes, 1 for injected nodes
        labels = np.zeros(num_total_nodes, dtype=int)

        if n_inj > 0:
            if inj_idx is not None:
                # Use provided injected node indices
                try:
                    inj_idx_np = np.array(inj_idx, dtype=int).ravel()
                    valid_mask = (inj_idx_np >= 0) & (inj_idx_np < num_total_nodes)
                    valid_inj_idx = inj_idx_np[valid_mask]
                    if len(valid_inj_idx) > 0:
                        labels[valid_inj_idx] = 1
                except Exception:
                    labels[-n_inj:] = 1  # Fallback plan
            else:
                labels[-n_inj:] = 1

        num_injected = np.sum(labels)
        if num_injected == 0:
            print("   Warning (PyOD): No injected nodes found, cannot perform calculation.")
            return
        if len(labels) - num_injected == 0:
            print("   Warning (PyOD): No original nodes found, cannot train model.")
            return

        # Calculate contamination ratio
        contamination_ratio = float(num_injected / num_total_nodes)
        # Ensure contamination ratio is within a reasonable range to avoid PyOD errors
        if contamination_ratio >= 0.5:
            print(f"   Warning (PyOD): Contamination ratio ({contamination_ratio:.2f}) >= 0.5, may lead to unreliable results. Capping at 0.499.")
            contamination_ratio = 0.499
        if contamination_ratio == 0:
            print(f"   Warning (PyOD): Contamination ratio ({contamination_ratio:.2f}) is 0, cannot perform detection.")
            return

        # Define the five specified detectors
        classifiers = {
            'IForest': IForest(contamination=contamination_ratio, random_state=42),
            'HBOS': HBOS(contamination=contamination_ratio),
            'PCA': PYOD_PCA(contamination=contamination_ratio, random_state=42),
            'COPOD': COPOD(contamination=contamination_ratio),
            'AutoEncoder': AutoEncoder(contamination=contamination_ratio, verbose=0, random_state=42)
        }

        # print(f"   (Total nodes: {num_total_nodes}, Injected nodes: {num_injected}, Contamination: {contamination_ratio:.4f})")
        for name, clf in classifiers.items():
            try:
                # 1. Train the model on all nodes
                clf.fit(attr_np)

                # 2. Get the raw outlier scores (higher score means more anomalous)
                scores = clf.decision_function(attr_np)

                # 3. Calculate the ROC AUC score to measure discriminative power
                # 0.5 means random guessing, 1.0 means perfect separation
                auc_score = roc_auc_score(labels, scores)
                print(f'   >>> {name:<12} AUC: {auc_score:.5f}')
            except Exception as e:
                print(f"   >>> {name:<12} failed to execute: {e}")

    except Exception as e:
        print(f"Error (evaluate_pyod_detectability): An error occurred during calculation: {e}")
        import traceback
        traceback.print_exc()


def evaluate_all(args, final_emb, num_added, final_adj, final_feat,
                 all_emb_list, inj_idx,
                 closeness_list, new_closeness,
                 save_file_prefix='evaluation_results'):
    """
    A unified function to call all evaluation functions.
    """
    print("\n--- === Starting Additional Evaluations === ---")
    num_total_nodes = 0
    num_original_nodes = -1

    current_num_nodes = 0
    if final_emb is not None:
        current_num_nodes = final_emb.shape[0]
    elif final_feat is not None:
        current_num_nodes = final_feat.shape[0]
    elif final_adj is not None:
        current_num_nodes = final_adj.shape[0]

    if current_num_nodes > 0 and isinstance(num_added, int) and num_added >= 0 and num_added <= current_num_nodes:
        num_total_nodes = current_num_nodes
        num_original_nodes = num_total_nodes - num_added
    else:
        print(
            f"Warning (evaluate_all): Could not determine valid node counts or number of injected nodes (num_total={current_num_nodes}, num_added={num_added}).")

    # 1. t-SNE Visualization
    print("\n   Evaluation Item 1: t-SNE Visualization...")
    try:
        valid_num_added = num_added if isinstance(num_added, int) and num_added >= 0 else 0
        # --- === Code correction here: removed 'eval_utils.' prefix === ---
        tsne_vis(emb=final_emb, n_injnode=valid_num_added, inj_idx=inj_idx, fig_save_file=save_file_prefix)
    except Exception as e:
        print(f"   Error (calling tsne_vis): {e}")

    # 2. PCA Visualization
    print("\n   Evaluation Item 2: PCA Visualization...")
    try:
        valid_num_added = num_added if isinstance(num_added, int) and num_added >= 0 else 0
        pca_vis(emb=final_emb, n_injnode=valid_num_added, inj_idx=inj_idx, fig_save_file=save_file_prefix)
    except Exception as e:
        print(f"   Error (calling pca_vis): {e}")

    # 3. Structural Attribute Distribution (Closeness) Histogram
    print("\n   Evaluation Item 3: Structural Attribute Histogram...")
    try:
        if closeness_list is not None and new_closeness is not None:
            hist_vis(struc_orig=closeness_list, struc_inj=new_closeness, fig_save_file=save_file_prefix,
                     attribute_name="Closeness Centrality")
        else:
            print("   Skipping calculation: Closeness data not provided.")
    except Exception as e:
        print(f"   Error (calling hist_vis): {e}")

    # 4. Laplacian Smoothness (Rayleigh Quotient)
    print("\n   Evaluation Item 4: Laplacian Smoothness...")
    try:
        emb_norm = 1.0
        if final_emb is not None:
            try:
                if isinstance(final_emb, torch.Tensor):
                    emb_norm = torch.norm(final_emb.cpu(), p=2, dim=1).mean().item()
                else:
                    emb_norm = np.linalg.norm(final_emb, ord=2, axis=1).mean()
                if np.isnan(emb_norm) or np.isinf(emb_norm) or emb_norm <= 0:
                    emb_norm = 1.0
            except Exception:
                emb_norm = 1.0
        rayleigh_quotient(adj=final_adj, emb_matrix=final_emb, normalization=emb_norm)
    except Exception as e:
        print(f"   Error (calling rayleigh_quotient): {e}")

    # 5. GraphPS
    print("\n   Evaluation Item 5: GraphPS...")
    try:
        if all_emb_list and inj_idx is not None:
            calculate_graphps(inj_idx=inj_idx, all_emb_list=all_emb_list, verbose=True)
        else:
            print("   Skipping calculation: Multi-layer embedding list or injection indices not provided.")
    except Exception as e:
        print(f"   Error (calling calculate_graphps): {e}")

    # 6. Closest Attribute Distance (CAD)
    print("\n   Evaluation Item 6: Closest Attribute Distance (CAD)...")
    try:
        if num_original_nodes != -1 and isinstance(num_added, int) and num_added >= 0 and final_feat is not None:
            feat_norm = 1.0
            try:
                if isinstance(final_feat, torch.Tensor):
                    feat_norm = torch.norm(final_feat.cpu(), p=2, dim=1).mean().item()
                elif isinstance(final_feat, np.ndarray):
                    feat_norm = np.linalg.norm(final_feat, ord=2, axis=1).mean()
                elif isinstance(final_feat, sp.spmatrix):
                    feat_dense = final_feat.toarray()
                    feat_norm = np.linalg.norm(feat_dense, ord=2, axis=1).mean()
                if np.isnan(feat_norm) or np.isinf(feat_norm) or feat_norm <= 0:
                    feat_norm = 1.0
            except Exception:
                feat_norm = 1.0
            closest_attr(attr_matrix=final_feat, n_orig=num_original_nodes, n_inj=num_added, normalization=feat_norm,
                         inj_idx=inj_idx)
        else:
            print("   Skipping calculation: Could not determine node counts or final_feat not provided.")
    except Exception as e:
        print(f"   Error (calling closest_attr): {e}")

    # 7. Node Detectability (PyOD - 5 Models)
    print("\n   Evaluation Item 7: Node Detectability (PyOD - 5 Models)...")
    try:
        if final_feat is not None:
            evaluate_pyod_detectability(
                attr_matrix=final_feat,
                n_orig=num_original_nodes,
                n_inj=num_added,
                inj_idx=inj_idx
            )
        else:
            print("   Skipping calculation: Node feature matrix (final_feat) not provided.")
    except Exception as e:
        print(f"   Error (calling evaluate_pyod_detectability): {e}")

    print("\n--- === End of Additional Evaluations === ---")