"""
Knowledge Graph GNN Encoder (SHEPHERD-based).

Heterogeneous GraphSAGE encoder for the HPO/disease/gene knowledge graph.
Based on SHEPHERD (Alsentzer et al., npj Digital Medicine 2025).
"""

import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, SAGEConv


class KnowledgeGraphGNN(nn.Module):
    """
    Heterogeneous GraphSAGE encoder for the HPO/disease/gene knowledge graph.

    Uses 3 GraphSAGE layers with mean aggregation, separate weight matrices
    per edge type, ReLU + dropout between layers, and outputs d-dimensional
    embeddings per node.

    GraphSAGE is chosen over GAT/GCN because it is inductive (can embed new
    nodes without retraining) and scales to 100K+ nodes with neighborhood
    sampling. SHEPHERD validated this choice on exactly our graph structure.
    """

    DEFAULT_EDGE_TYPES = [
        ("phenotype", "is_a", "phenotype"),
        ("phenotype", "rev_is_a", "phenotype"),
        ("phenotype", "associated_with", "disease"),
        ("disease", "rev_associated_with", "phenotype"),
        ("gene", "causes", "disease"),
        ("disease", "rev_causes", "gene"),
        ("gene", "associated_with", "phenotype"),
        ("phenotype", "rev_associated_with", "gene"),
    ]

    def __init__(
        self,
        in_channels: int = 64,
        hidden_channels: int = 128,
        out_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
        edge_types: list = None,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        if edge_types is None:
            edge_types = self.DEFAULT_EDGE_TYPES

        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            out_ch = hidden_channels if i < num_layers - 1 else out_channels
            conv_dict = {}
            for edge_type in edge_types:
                conv_dict[edge_type] = SAGEConv(in_ch, out_ch)
            self.convs.append(HeteroConv(conv_dict, aggr="mean"))

        self.norms = nn.ModuleDict()
        for node_type in ["phenotype", "disease", "gene"]:
            self.norms[node_type] = nn.ModuleList([
                nn.LayerNorm(hidden_channels if i < num_layers - 1 else out_channels)
                for i in range(num_layers)
            ])

        self.drop = nn.Dropout(dropout)

    def forward(self, x_dict: dict, edge_index_dict: dict) -> dict:
        """
        Forward pass through all GNN layers.

        Args:
            x_dict: {node_type: tensor (n_nodes, in_channels)}
            edge_index_dict: {edge_type_tuple: tensor (2, n_edges)}

        Returns:
            {node_type: tensor (n_nodes, out_channels)}
        """
        for i, conv in enumerate(self.convs):
            x_dict = conv(x_dict, edge_index_dict)
            for node_type in x_dict:
                if node_type in self.norms:
                    x_dict[node_type] = self.norms[node_type][i](x_dict[node_type])
                if i < self.num_layers - 1:
                    x_dict[node_type] = torch.relu(x_dict[node_type])
                    x_dict[node_type] = self.drop(x_dict[node_type])
        return x_dict

    def encode_patient(
        self,
        phenotype_embeddings: torch.Tensor,
        observed_phenotype_indices: list,
        pooling: str = "mean",
    ) -> torch.Tensor:
        """
        Encode a patient as a pooled embedding of their observed phenotype nodes.

        Args:
            phenotype_embeddings: (n_phenotypes, d) pre-computed GNN embeddings
            observed_phenotype_indices: list of phenotype node indices
            pooling: "mean", "max", or "attention"

        Returns:
            patient_embedding: (d,) vector
        """
        if not observed_phenotype_indices:
            return torch.zeros(phenotype_embeddings.shape[1])

        obs_embeds = phenotype_embeddings[observed_phenotype_indices]

        if pooling == "mean":
            return obs_embeds.mean(dim=0)
        elif pooling == "max":
            return obs_embeds.max(dim=0).values
        elif pooling == "attention":
            attn_weights = torch.softmax(obs_embeds @ obs_embeds.mean(dim=0), dim=0)
            return (attn_weights.unsqueeze(1) * obs_embeds).sum(dim=0)
        else:
            raise ValueError(f"Unknown pooling: {pooling}")
