# JANUS

This repository is the official appendix code for our paper, "JANUS: A Novel Framework for Node Injection Attacks on Graph Neural Networks". The purpose of this code is to reproduce the attack experiments using our pre-trained models.

## Dependencies

The main libraries and their specific versions used in our experiments are as follows:

-   `torch==1.11.0`
-   `dgl==0.9.0`
-   `pyro-ppl==1.8.1`

## Directory Structure

To run the experiments, please ensure your project follows this structure:

```
JANUS/
|   README.md
|   attack_main.py      # The main script for running attacks
|   attack_utils.py
|   model.py
|   evaluation_utils.py
|   gnn_models.py
|
|----datasets/
|    |   citeseer.npz
|    |   ... (other dataset files)
|
|----result/
     |   citeseer_gcn_n1_e1_mrXX.XX_checkpoint.pt
     |   ... (all pre-trained models are located here directly)
```

## Training JANUS

For our experiments, the number of discrete latent codes (`--num_discrete_codes`) is set to match the number of classes for each dataset. Below are the example commands to train the JANUS attack agent on the eight benchmark datasets. The parameter `--ot_loss_weight` has been set to the optimal value for each dataset as reported in our paper. Other parameters use the default settings.

------



### 1. Cora

Bash

```
python attack_main.py --dataset cora --victim_model gcn --node_budget 1 --edge_budget 1 --num_discrete_codes 7 --ot_loss_weight 0.01 --enable-evaluation
```

------



### 2. Citeseer

Bash

```
python attack_main.py --dataset citeseer --victim_model gcn --node_budget 1 --edge_budget 1 --num_discrete_codes 6 --ot_loss_weight 1.0 
```

------



### 3. UAI

Bash

```
python attack_main.py --dataset uai --victim_model gcn --node_budget 1 --edge_budget 1 --num_discrete_codes 19 --ot_loss_weight 0.5 
```

------



### 4. Amazon Photo

Bash

```
python attack_main.py --dataset amaphoto --victim_model gcn --node_budget 1 --edge_budget 1 --num_discrete_codes 8 --ot_loss_weight 0.1 
```

------



### 5. OGB-Products

Bash

```
python attack_main.py --dataset ogbproducts --victim_model gcn --node_budget 1 --edge_budget 1 --num_discrete_codes 35 --ot_loss_weight 0.1 
```

------



### 6. Cora-ML

Bash

```
python attack_main.py --dataset cora_ml --victim_model gcn --node_budget 1 --edge_budget 1 --num_discrete_codes 7 --ot_loss_weight 0.1 
```

------



### 7. Pubmed

Bash

```
python attack_main.py --dataset pubmed --victim_model gcn --node_budget 1 --edge_budget 1 --num_discrete_codes 3 --ot_loss_weight 0.1 
```

------



### 8. WIKI-CS

Bash

```
python attack_main.py --dataset wiki_cs --victim_model gcn --node_budget 1 --edge_budget 1 --num_discrete_codes 10 --ot_loss_weight 0.1 
```



## Attacking with Pre-Trained Models



This section provides the commands to reproduce the attack results from our paper by loading the corresponding pre-trained models.Due to file size limitations, we have included the saved model files (.pt files) for Citeseer and Pubmed.

**Please note:** Replace the placeholder filenames (`..._mrXX.XX_checkpoint.pt`) with the actual filenames from your `result/` directory.

These commands attack each target node with a budget of 1 injected node and 1 edge.

- **Cora:**

  Bash

  ```
  python attack_main.py --dataset cora --victim_model gcn --node_budget 1 --edge_budget 1 --load_checkpoint ./result/cora_gcn_n1_e1_mrXX.XX_checkpoint.pt
  ```

- **Citeseer:**

  Bash

  ```
  python attack_main.py --dataset citeseer --victim_model gcn --node_budget 1 --edge_budget 1 --load_checkpoint ./result/citeseer_gcn_n1_e1_mrXX.XX_checkpoint.pt
  ```

- **UAI:**

  Bash

  ```
  python attack_main.py --dataset uai --victim_model gcn --node_budget 1 --edge_budget 1 --load_checkpoint ./result/uai_gcn_n1_e1_mrXX.XX_checkpoint.pt
  ```

- **Amazon Photo:**

  Bash

  ```
  python attack_main.py --dataset amaphoto --victim_model gcn --node_budget 1 --edge_budget 1 --load_checkpoint ./result/amaphoto_gcn_n1_e1_mrXX.XX_checkpoint.pt
  ```

- **OGB-Products:**

  Bash

  ```
  python attack_main.py --dataset ogbproducts --victim_model gcn --node_budget 1 --edge_budget 1 --load_checkpoint ./result/ogbproducts_gcn_n1_e1_mrXX.XX_checkpoint.pt
  ```

- **Cora-ML:**

  Bash

  ```
  python attack_main.py --dataset cora_ml --victim_model gcn --node_budget 1 --edge_budget 1 --load_checkpoint ./result/cora_ml_gcn_n1_e1_mrXX.XX_checkpoint.pt
  ```

- **Pubmed:**

  Bash

  ```
  python attack_main.py --dataset pubmed --victim_model gcn --node_budget 1 --edge_budget 1 --load_checkpoint ./result/pubmed_gcn_n1_e1_mrXX.XX_checkpoint.pt
  ```

- **WIKI-CS:**

  Bash

  ```
  python attack_main.py --dataset wiki_cs --victim_model gcn --node_budget 1 --edge_budget 1 --load_checkpoint ./result/wiki_cs_gcn_n1_e1_mrXX.XX_checkpoint.pt
  ```

------



## Attacking a Robust Model

This scenario demonstrates JANUS's effectiveness against a GNN model that has been enhanced with a defense mechanism (e.g., GNNGuard). The attack is performed with a global budget of 2099 injected nodes across the entire test set of OGB-Products.

- **Training Command:**

  Bash

  ```
  python attack_main.py --dataset ogbproducts --victim_model gcnguard --global_node_budget 2099 --edge_budget 7 --ot_loss_weight 0.1
  ```