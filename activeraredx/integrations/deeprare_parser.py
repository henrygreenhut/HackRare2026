"""
DeepRare Output Parser.

Parses DeepRare's natural-language ranked diagnoses into structured
{disease_id, disease_name, confidence, reasoning} format.
"""

import re
from typing import List, Dict, Optional


# Matches: ## **DISEASE NAME** (Rank #X/5) or similar LLM heading variants
_RANK_HEADING_RE = re.compile(
    r"##\s*\*{0,2}\s*(.+?)\s*\*{0,2}\s*\(Rank\s*#?(\d+)\s*/\s*\d+\)",
    re.IGNORECASE,
)

# Fallback: numbered list like "1. **Disease Name**"
_NUMBERED_RE = re.compile(
    r"^\s*(\d+)\.\s*\*{0,2}\s*(.+?)\s*\*{0,2}\s*$",
    re.MULTILINE,
)

# Reasoning block following each disease heading
_REASONING_RE = re.compile(
    r"\*{0,2}Diagnostic Reasoning:?\*{0,2}\s*(.*?)(?=\n##|\n\d+\.\s|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def parse_deeprare_output(raw: Dict) -> Dict:
    """
    Parse DeepRare's raw JSON output into a structured differential.

    DeepRare returns a dict with keys like ``final_diagnois`` (their typo)
    or ``first_round_result`` containing markdown-formatted ranked diagnoses.

    Returns:
        {
            "diseases": [{"name": str, "rank": int, "reasoning": str}, ...],
            "raw_text": str,
        }
    """
    text = _extract_text(raw)
    if not text:
        return {"diseases": [], "raw_text": ""}

    diseases = _parse_ranked_headings(text)
    if not diseases:
        diseases = _parse_numbered_list(text)

    # Attach reasoning blocks
    reasoning_blocks = _extract_reasoning_blocks(text, len(diseases))
    for i, disease in enumerate(diseases):
        if i < len(reasoning_blocks):
            disease["reasoning"] = reasoning_blocks[i]

    return {"diseases": diseases, "raw_text": text}


def normalize_confidence(diseases: List[Dict]) -> List[Dict]:
    """
    Convert rank positions to confidence scores via reciprocal-rank normalization.

    Score for rank r = (1/r) / sum(1/r for all ranks).
    """
    if not diseases:
        return diseases

    rr_scores = [1.0 / d["rank"] for d in diseases]
    total = sum(rr_scores)
    for d, rr in zip(diseases, rr_scores):
        d["confidence"] = rr / total if total > 0 else 0.0
    return diseases


def _extract_text(raw: Dict) -> str:
    """Extract the diagnosis text from DeepRare's raw output."""
    # Try their known field names in priority order
    for key in ("final_diagnois", "final_diagnosis", "first_round_result", "result"):
        val = raw.get(key)
        if val and isinstance(val, str) and len(val.strip()) > 10:
            return val.strip()
    # Fall back to any string field that looks like a diagnosis
    for val in raw.values():
        if isinstance(val, str) and "rank" in val.lower() and len(val) > 50:
            return val.strip()
    return ""


def _parse_ranked_headings(text: str) -> List[Dict]:
    """Parse ## **Disease Name** (Rank #X/5) format."""
    matches = _RANK_HEADING_RE.findall(text)
    diseases = []
    seen = set()
    for name, rank_str in matches:
        name = name.strip().strip("*").strip()
        rank = int(rank_str)
        if name.lower() not in seen:
            seen.add(name.lower())
            diseases.append({"name": name, "rank": rank, "reasoning": ""})
    diseases.sort(key=lambda d: d["rank"])
    return diseases


def _parse_numbered_list(text: str) -> List[Dict]:
    """Fallback parser for numbered-list format."""
    matches = _NUMBERED_RE.findall(text)
    diseases = []
    seen = set()
    for rank_str, name in matches:
        name = name.strip().strip("*").strip(":").strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        diseases.append({"name": name, "rank": int(rank_str), "reasoning": ""})
    diseases.sort(key=lambda d: d["rank"])
    return diseases


def _extract_reasoning_blocks(text: str, n_diseases: int) -> List[str]:
    """Extract reasoning text following each disease heading."""
    matches = _REASONING_RE.findall(text)
    blocks = [m.strip() for m in matches]
    # Pad to match disease count
    while len(blocks) < n_diseases:
        blocks.append("")
    return blocks[:n_diseases]
