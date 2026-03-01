#!/bin/bash
# ActiveRareDx Data Download Script
# Downloads all required datasets from Section 4 of the spec.

set -e

DATA_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "=== ActiveRareDx Data Download ==="
echo "Download directory: $DATA_DIR"
echo ""

# 4.1 HPO Annotations (phenotype.hpoa) — PRIMARY
echo "[1/6] Downloading HPO Annotations (phenotype.hpoa)..."
if [ ! -f "$DATA_DIR/phenotype.hpoa" ]; then
    wget -q --show-progress -O "$DATA_DIR/phenotype.hpoa" \
        "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/phenotype.hpoa"
    echo "  Done."
else
    echo "  Already exists, skipping."
fi

# 4.2 HPO Ontology (hp.obo)
echo "[2/6] Downloading HPO Ontology (hp.obo)..."
if [ ! -f "$DATA_DIR/hp.obo" ]; then
    wget -q --show-progress -O "$DATA_DIR/hp.obo" \
        "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.obo"
    echo "  Done."
else
    echo "  Already exists, skipping."
fi

# 4.3 Orphanet Disease Annotations (en_product4.xml)
echo "[3/6] Downloading Orphanet Disease Annotations (en_product4.xml)..."
if [ ! -f "$DATA_DIR/en_product4.xml" ]; then
    wget -q --show-progress -O "$DATA_DIR/en_product4.xml" \
        "https://www.orphadata.com/data/xml/en_product4.xml"
    echo "  Done."
else
    echo "  Already exists, skipping."
fi

# 4.4 Orphanet Cross-References (en_product1.xml)
echo "[4/6] Downloading Orphanet Cross-References (en_product1.xml)..."
if [ ! -f "$DATA_DIR/en_product1.xml" ]; then
    wget -q --show-progress -O "$DATA_DIR/en_product1.xml" \
        "https://www.orphadata.com/data/xml/en_product1.xml"
    echo "  Done."
else
    echo "  Already exists, skipping."
fi

# 4.5 HPO Gene-Phenotype annotations
echo "[5/6] Downloading HPO Gene-Phenotype annotations..."
if [ ! -f "$DATA_DIR/genes_to_phenotypes.txt" ]; then
    wget -q --show-progress -O "$DATA_DIR/genes_to_phenotypes.txt" \
        "https://ci.monarchinitiative.org/view/hpo/job/hpo.annotations/lastSuccessfulBuild/artifact/rare-disease/util/annotation/genes_to_phenotype.txt"
    echo "  Done."
else
    echo "  Already exists, skipping."
fi

# 4.6 RareBench (via HuggingFace datasets library)
echo "[6/6] Downloading RareBench dataset..."
if [ ! -d "$DATA_DIR/rarebench" ]; then
    mkdir -p "$DATA_DIR/rarebench"
    python -c "
from datasets import load_dataset
import json, os
ds = load_dataset('chenxz/RareBench')
out_dir = os.path.join('$DATA_DIR', 'rarebench')
for split_name in ds:
    records = [dict(row) for row in ds[split_name]]
    with open(os.path.join(out_dir, f'{split_name}.json'), 'w') as f:
        json.dump(records, f, indent=2)
    print(f'  Saved {split_name}: {len(records)} cases')
print('  Done.')
"
else
    echo "  Already exists, skipping."
fi

echo ""
echo "=== NOTE ==="
echo "The following data sources require manual download:"
echo ""
echo "  OMIM genemap2.txt:"
echo "    URL: https://omim.org/downloads"
echo "    Requires free academic license. Place at: $DATA_DIR/genemap2.txt"
echo ""
echo "  SHEPHERD pre-trained weights + KG:"
echo "    git clone https://github.com/mims-harvard/SHEPHERD.git $DATA_DIR/shepherd"
echo "    Follow README for Harvard Dataverse download links."
echo ""
echo "=== Download complete ==="
