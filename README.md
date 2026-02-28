# ActiveRareDx v2

**GNN + Partial-VAE decision-support layer for rare disease diagnosis**

> *"DeepRare tells you what it could be. ActiveRareDx tells you what to do next."*

ActiveRareDx wraps around DeepRare's rare disease differential diagnosis, using learned phenotype embeddings and information-theoretic active acquisition to recommend the next best diagnostic step with equalized conformal coverage guarantees and equity-aware acquisition steering.

## Architecture

- **Model 1 — GNN Encoder:** SHEPHERD-based heterogeneous GraphSAGE on HPO/gene/disease knowledge graph (100K nodes, 1.7M edges)
- **Model 2 — Partial VAE:** EDDI-inspired set-encoder VAE for active phenotype acquisition with information gain in latent space
- **Equity Layer 1:** VAE reconstruction entropy as data-quality score (aleatoric vs. epistemic decomposition)
- **Equity Layer 2:** Group-conditional conformal prediction (Mondrian RAPS) for equalized coverage
- **Equity Layer 3:** Equity-aware acquisition steering for under-documented patients

## Quick Start

```bash
# Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Download data
make download

# Training (GPU)
make train
# or CPU:
make train-cpu

# Start API
make serve-api

# Start UI
make serve-ui

# CLI
python -m cli.main analyze --hpo HP:0001382,HP:0000974,HP:0001519 --confidence 0.90

# Evaluate
make evaluate

# Tests
make test
```

## Project Structure

```
ActiveRareDx/
├── activeraredx/          # Core Python package
│   ├── models/            # GNN, Partial VAE, conformal, IG engines
│   ├── modules/           # Phenotype resolver, action mapper, equity
│   ├── data/              # KG builder, data loaders
│   └── integrations/      # DeepRare mock + live interface
├── training/              # Training scripts + HPC job
├── api/                   # FastAPI backend
├── ui/                    # Streamlit frontend
├── cli/                   # Typer CLI
├── evaluation/            # RareBench eval + equity demos
└── tests/                 # Unit + integration tests
```

## Key Results (Expected)

| Metric | Target |
|---|---|
| VAE Disease Accuracy (Top-1) | >40% |
| Conformal Coverage (per-group) | >=85% |
| Coverage Gap (max difference) | <10% |
| Steps to Diagnosis | <5 |
| RE-Accuracy Correlation | rho < -0.25 |

## Citations

1. Zhao et al., "DeepRare" — *Nature* 2026
2. Ma et al., "EDDI" — *ICML* 2019
3. Alsentzer et al., "SHEPHERD" — *npj Digital Medicine* 2025
4. Angelopoulos et al., "RAPS" — *ICLR* 2021
5. Vovk et al., "Mondrian Confidence Machines" — *ICML Workshop* 2003
6. Zhou & Sesia, "Equalized Coverage" — *NeurIPS* 2024

## License

MIT

---

*HackRare 2026 | Genomic Diagnostics Track | February 28-March 1*
