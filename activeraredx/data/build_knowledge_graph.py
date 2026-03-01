"""
Knowledge Graph Construction.

Builds a heterogeneous PyTorch Geometric graph combining HPO, OMIM,
Orphanet, and gene-phenotype data for the GNN encoder.

Node types:
    phenotype: HPO terms (~16K)
    disease: OMIM + Orphanet diseases (~12K)
    gene: HGNC gene symbols (~19K)

Edge types:
    (phenotype, is_a, phenotype): HPO ontology hierarchy
    (phenotype, associated_with, disease): from phenotype.hpoa
    (gene, causes, disease): from genemap2.txt
    (gene, associated_with, phenotype): from HPO gene-phenotype annotations
"""

import torch
import pandas as pd
import obonet
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from typing import Dict

from activeraredx.modules.phenotype_resolver import parse_frequency


class KnowledgeGraphBuilder:
    """Build the heterogeneous knowledge graph for the GNN."""

    def __init__(
        self,
        hpo_obo_path: str,
        hpoa_path: str,
        genemap_path: str = "",
        gene_pheno_path: str = "",
    ):
        self.hpo_graph = obonet.read_obo(hpo_obo_path)
        self.hpoa = self._load_hpoa(hpoa_path)
        self.genemap = self._load_genemap(genemap_path) if genemap_path else pd.DataFrame()
        self.gene_pheno_path = gene_pheno_path

        self.phenotype_to_idx: Dict[str, int] = {}
        self.disease_to_idx: Dict[str, int] = {}
        self.gene_to_idx: Dict[str, int] = {}

    def build(self) -> HeteroData:
        """Build PyTorch Geometric HeteroData object."""
        data = HeteroData()

        phenotype_ids = sorted(
            n for n in self.hpo_graph.nodes() if n.startswith("HP:")
        )
        disease_ids = sorted(self.hpoa["database_id"].unique())
        gene_ids = sorted(self.genemap["gene_symbol"].unique()) if len(self.genemap) > 0 else []

        self.phenotype_to_idx = {pid: i for i, pid in enumerate(phenotype_ids)}
        self.disease_to_idx = {did: i for i, did in enumerate(disease_ids)}
        self.gene_to_idx = {gid: i for i, gid in enumerate(gene_ids)}

        n_phenotypes = len(phenotype_ids)
        n_diseases = len(disease_ids)
        n_genes = len(gene_ids)

        data["phenotype"].num_nodes = n_phenotypes
        data["disease"].num_nodes = n_diseases
        data["gene"].num_nodes = n_genes

        data["phenotype"].node_ids = phenotype_ids
        data["disease"].node_ids = disease_ids
        data["gene"].node_ids = gene_ids

        self.node_type_ranges = {
            "phenotype": (0, n_phenotypes),
            "disease": (n_phenotypes, n_phenotypes + n_diseases),
            "gene": (n_phenotypes + n_diseases, n_phenotypes + n_diseases + n_genes),
        }
        self.total_nodes = n_phenotypes + n_diseases + n_genes

        # HPO ontology edges: phenotype -[is_a]-> phenotype
        is_a_src, is_a_dst = [], []
        for child, parent in self.hpo_graph.edges():
            if child in self.phenotype_to_idx and parent in self.phenotype_to_idx:
                is_a_src.append(self.phenotype_to_idx[child])
                is_a_dst.append(self.phenotype_to_idx[parent])
        if is_a_src:
            data["phenotype", "is_a", "phenotype"].edge_index = torch.tensor(
                [is_a_src, is_a_dst], dtype=torch.long
            )

        # Phenotype-disease associations from HPOA
        pd_src, pd_dst, pd_weight = [], [], []
        for _, row in self.hpoa.iterrows():
            hpo_id = row["hpo_id"]
            disease_id = row["database_id"]
            freq = parse_frequency(row.get("frequency", ""))
            if hpo_id in self.phenotype_to_idx and disease_id in self.disease_to_idx:
                pd_src.append(self.phenotype_to_idx[hpo_id])
                pd_dst.append(self.disease_to_idx[disease_id])
                pd_weight.append(freq)
        if pd_src:
            data["phenotype", "associated_with", "disease"].edge_index = torch.tensor(
                [pd_src, pd_dst], dtype=torch.long
            )
            data["phenotype", "associated_with", "disease"].edge_attr = torch.tensor(
                pd_weight, dtype=torch.float
            ).unsqueeze(1)

        # Gene-disease from OMIM genemap
        if len(self.genemap) > 0:
            gd_src, gd_dst = [], []
            for _, row in self.genemap.iterrows():
                gene = row["gene_symbol"]
                disease = row.get("disease_id", "")
                if gene in self.gene_to_idx and disease in self.disease_to_idx:
                    gd_src.append(self.gene_to_idx[gene])
                    gd_dst.append(self.disease_to_idx[disease])
            if gd_src:
                data["gene", "causes", "disease"].edge_index = torch.tensor(
                    [gd_src, gd_dst], dtype=torch.long
                )

        # Gene-phenotype from HPO gene-phenotype file
        if self.gene_pheno_path:
            self._add_gene_phenotype_edges(data)

        # Add reverse edges for message passing in both directions
        data = ToUndirected()(data)

        return data

    def _add_gene_phenotype_edges(self, data: HeteroData):
        """Add gene-phenotype edges from genes_to_phenotypes.txt."""
        try:
            gp_src, gp_dst = [], []
            with open(self.gene_pheno_path) as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    fields = line.strip().split("\t")
                    if len(fields) >= 4:
                        gene_symbol = fields[1]
                        hpo_id = fields[3]
                        if (
                            gene_symbol in self.gene_to_idx
                            and hpo_id in self.phenotype_to_idx
                        ):
                            gp_src.append(self.gene_to_idx[gene_symbol])
                            gp_dst.append(self.phenotype_to_idx[hpo_id])
            if gp_src:
                data["gene", "associated_with", "phenotype"].edge_index = torch.tensor(
                    [gp_src, gp_dst], dtype=torch.long
                )
        except FileNotFoundError:
            pass

    def _load_hpoa(self, path: str) -> pd.DataFrame:
        """Load phenotype.hpoa, filtering for phenotypic abnormalities."""
        df = pd.read_csv(path, sep="\t", comment="#")
        col_map = {}
        for col in df.columns:
            if col.lower().replace("_", "") in ("databaseid",):
                col_map[col] = "database_id"
            elif col.lower().replace("_", "") in ("hpoid",):
                col_map[col] = "hpo_id"
        df = df.rename(columns=col_map)

        if "aspect" in df.columns:
            df = df[df["aspect"] == "P"]
        if "qualifier" in df.columns:
            df = df[df["qualifier"] != "NOT"]
        return df

    def _load_genemap(self, path: str) -> pd.DataFrame:
        """Load OMIM genemap2.txt."""
        try:
            df = pd.read_csv(path, sep="\t", comment="#", low_memory=False)
            if "Approved Gene Symbol" in df.columns:
                df = df.rename(columns={"Approved Gene Symbol": "gene_symbol"})
            elif len(df.columns) > 8:
                df.columns = [f"col_{i}" for i in range(len(df.columns))]
                df = df.rename(columns={"col_8": "gene_symbol"})
            return df
        except Exception:
            return pd.DataFrame(columns=["gene_symbol"])

    def to_homogeneous(self, hetero_data: HeteroData = None):
        """
        Convert the HeteroData graph to a homogeneous edge_index.

        Node ordering: [phenotype_0..N_p, disease_0..N_d, gene_0..N_g]
        Edge indices are remapped to the unified node space.

        Returns:
            edge_index: (2, E) tensor in the unified node space
            node_type_ranges: {"phenotype": (0, N_p), "disease": (N_p, N_p+N_d), ...}
            total_nodes: int
        """
        if hetero_data is None:
            hetero_data = self.build()

        offsets = {
            "phenotype": self.node_type_ranges["phenotype"][0],
            "disease": self.node_type_ranges["disease"][0],
            "gene": self.node_type_ranges["gene"][0],
        }

        all_src, all_dst = [], []
        for edge_type in hetero_data.edge_types:
            src_type, _, dst_type = edge_type
            store = hetero_data[edge_type]
            if not hasattr(store, "edge_index") or store.edge_index is None:
                continue
            ei = store.edge_index
            all_src.append(ei[0] + offsets[src_type])
            all_dst.append(ei[1] + offsets[dst_type])

        if all_src:
            edge_index = torch.stack([
                torch.cat(all_src),
                torch.cat(all_dst),
            ])
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long)

        return edge_index, self.node_type_ranges, self.total_nodes

    def get_disease_phenotype_map(self) -> Dict[str, Dict[str, float]]:
        """Build {disease_id: {hpo_id: frequency}} map."""
        dpm = {}
        for _, row in self.hpoa.iterrows():
            disease_id = str(row.get("database_id", ""))
            hpo_id = str(row.get("hpo_id", ""))
            freq = parse_frequency(row.get("frequency", ""))
            if disease_id and hpo_id:
                if disease_id not in dpm:
                    dpm[disease_id] = {}
                dpm[disease_id][hpo_id] = freq
        return dpm
