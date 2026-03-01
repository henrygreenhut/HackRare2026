# ActiveRareDx v2 — Architecture Diagram

> Render at [mermaid.live](https://mermaid.live) and export as SVG/PNG for slides.

```mermaid
flowchart LR
    classDef input fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
    classDef ext fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#bf360c
    classDef model fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1
    classDef equity fill:#fce4ec,stroke:#c62828,stroke-width:2px,color:#b71c1c
    classDef output fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px,color:#4a148c
    classDef fusion fill:#fff9c4,stroke:#f9a825,stroke-width:2px,color:#f57f17

    IN(["Patient<br/>HPO terms"]):::input

    subgraph DIAGNOSE [" Diagnose "]
        DR["DeepRare<br/><i>disease ranking</i>"]:::ext
        GNN["GNN Encoder<br/><i>3× GATv2 → 512-d</i>"]:::model
        VAE["Partial VAE<br/><i>PointNet → z(32) → dual decode</i>"]:::model
        FUSE["Log-Linear Fusion<br/><i>P_VAE ⊗ P_DeepRare</i>"]:::fusion
    end

    subgraph ACQUIRE [" What to do next "]
        IG["Dual IG Engine<br/><i>0.6 VAE + 0.4 Bayesian</i>"]:::model
        STEER["Equity Steering<br/><i>boost under-documented</i>"]:::equity
    end

    subgraph GUARANTEE [" Equity guarantees "]
        RE["Recon. Entropy<br/><i>epistemic vs aleatoric</i>"]:::equity
        CONF["Conformal Sets<br/><i>Mondrian RAPS ≥90%</i>"]:::equity
    end

    WWCMM["WWCMM<br/><i>what would change<br/>my mind</i>"]:::output

    OUT(["Response<br/>differential + next steps<br/>+ prediction set<br/>+ equity audit"]):::output

    IN --> DR & GNN
    GNN -->|"512-d embeddings"| VAE
    DR -->|"scores"| FUSE
    VAE -->|"disease probs"| FUSE
    VAE -->|"phenotype recon"| RE
    FUSE --> IG
    FUSE --> CONF
    RE -->|"quality group"| CONF
    RE -->|"epistemic signal"| STEER
    IG --> STEER
    VAE -->|"pheno probs"| WWCMM

    STEER --> OUT
    CONF --> OUT
    WWCMM --> OUT
```

### Rendering
- **mermaid.live** — Paste the block, export as SVG/PNG for slides.
- **GitHub** — Renders natively in `.md` files.
- **VS Code** — Use the "Mermaid Markdown" extension to preview.
