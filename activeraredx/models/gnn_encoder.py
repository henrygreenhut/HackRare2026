"""
Knowledge Graph GNN Encoder (SHEPHERD-compatible).

Homogeneous GATv2Conv encoder matching SHEPHERD's pretrained architecture
(Alsentzer et al., npj Digital Medicine 2025) for direct weight loading
and fine-tuning on the HPO/disease/gene knowledge graph.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import GATv2Conv, BatchNorm, LayerNorm


class KnowledgeGraphGNN(nn.Module):
    """
    Homogeneous GATv2Conv encoder matching SHEPHERD's NodeEmbeder.

    Architecture: nn.Embedding -> 3x GATv2Conv with batch_layer normalization.
    Operates on a homogeneous graph where phenotype, disease, and gene nodes
    share a single node space with index ranges tracked externally.
    """

    def __init__(
        self,
        num_nodes: int,
        nfeat: int = 256,
        hidden: int = 64,
        output: int = 256,
        n_heads: int = 2,
        dropout: float = 0.3,
        n_layers: int = 3,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.nfeat = nfeat
        self.hidden = hidden
        self.output = output
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.out_channels = output * n_heads
        self.use_gradient_checkpointing = use_gradient_checkpointing

        nhid1 = hidden * 2
        nhid2 = hidden

        self.node_emb = nn.Embedding(num_nodes, nfeat)

        self.convs = nn.ModuleList()
        self.convs.append(GATv2Conv(nfeat, nhid1, n_heads))
        if n_layers == 3:
            self.convs.append(GATv2Conv(nhid1 * n_heads, nhid2, n_heads))
            self.convs.append(GATv2Conv(nhid2 * n_heads, output, n_heads))
        else:
            self.convs.append(GATv2Conv(nhid1 * n_heads, output, n_heads))

        self.batch_norms = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.batch_norms.append(BatchNorm(nhid1 * n_heads))
        self.layer_norms.append(LayerNorm(nhid1 * n_heads))
        if n_layers == 3:
            self.batch_norms.append(BatchNorm(nhid2 * n_heads))
            self.layer_norms.append(LayerNorm(nhid2 * n_heads))

    def _conv_block(self, i: int, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Single conv + norm block, factored out for gradient checkpointing."""
        x = self.convs[i](x, edge_index)
        if i < self.n_layers - 1:
            x = self.layer_norms[i](x)
            x = F.leaky_relu(x)
            x = self.batch_norms[i](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, edge_index: torch.Tensor, n_ids: torch.Tensor = None) -> torch.Tensor:
        """
        Full-batch forward pass.

        Uses gradient checkpointing when enabled to reduce peak GPU memory
        by recomputing layer intermediates during backward instead of caching.

        Args:
            edge_index: (2, E) homogeneous edge index
            n_ids: optional node IDs for mini-batch; if None, embeds all nodes

        Returns:
            (num_nodes, output * n_heads) node embeddings
        """
        if n_ids is None:
            n_ids = torch.arange(self.node_emb.weight.shape[0], device=edge_index.device)

        x = self.node_emb(n_ids)

        for i in range(len(self.convs)):
            if self.use_gradient_checkpointing and self.training:
                x = grad_checkpoint(
                    self._conv_block, i, x, edge_index, use_reentrant=False
                )
            else:
                x = self._conv_block(i, x, edge_index)

        return x

    @staticmethod
    def get_typed_embeddings(
        all_embeddings: torch.Tensor,
        node_type_ranges: dict,
    ) -> dict:
        """
        Split flat embedding tensor into per-type embeddings.

        Args:
            all_embeddings: (total_nodes, d)
            node_type_ranges: {"phenotype": (0, N_p), "disease": (N_p, N_p+N_d), ...}

        Returns:
            {"phenotype": (N_p, d), "disease": (N_d, d), ...}
        """
        result = {}
        for node_type, (start, end) in node_type_ranges.items():
            result[node_type] = all_embeddings[start:end]
        return result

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
            return torch.zeros(phenotype_embeddings.shape[1],
                               device=phenotype_embeddings.device)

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
