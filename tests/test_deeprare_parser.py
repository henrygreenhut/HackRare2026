"""
Tests for DeepRare output parser and disease name resolver.
"""

import pytest
from activeraredx.integrations.deeprare_parser import (
    parse_deeprare_output,
    normalize_confidence,
)
from activeraredx.integrations.disease_resolver import DiseaseNameResolver


# ── Sample DeepRare outputs ──

RANKED_HEADING_OUTPUT = """
## **Ehlers-Danlos Syndrome** (Rank #1/5)

**Diagnostic Reasoning:** The combination of joint hypermobility, skin hyperextensibility, and easy bruising strongly suggests EDS. The autosomal dominant inheritance pattern is consistent.

## **Marfan Syndrome** (Rank #2/5)

**Diagnostic Reasoning:** Tall stature and joint hypermobility could indicate Marfan, but the skin findings are more characteristic of EDS.

## **Osteogenesis Imperfecta** (Rank #3/5)

**Diagnostic Reasoning:** Bone fragility and blue sclerae would support OI, though joint hypermobility is less typical.

## **Loeys-Dietz Syndrome** (Rank #4/5)

**Diagnostic Reasoning:** Arterial tortuosity and skeletal findings overlap with EDS but are distinct.

## **Stickler Syndrome** (Rank #5/5)

**Diagnostic Reasoning:** Joint hypermobility and myopia are consistent but vitreous anomalies are missing.
"""

NUMBERED_LIST_OUTPUT = """
1. **Ehlers-Danlos Syndrome**
2. **Marfan Syndrome**
3. **Osteogenesis Imperfecta**
4. **Loeys-Dietz Syndrome**
5. **Stickler Syndrome**
"""

MALFORMED_OUTPUT = """
This is some text without any ranked diagnoses.
No diseases here.
"""


class TestParseRankedHeadings:
    def test_parses_five_diseases(self):
        raw = {"final_diagnois": RANKED_HEADING_OUTPUT}
        result = parse_deeprare_output(raw)
        assert len(result["diseases"]) == 5

    def test_disease_names_correct(self):
        raw = {"final_diagnois": RANKED_HEADING_OUTPUT}
        result = parse_deeprare_output(raw)
        names = [d["name"] for d in result["diseases"]]
        assert names[0] == "Ehlers-Danlos Syndrome"
        assert names[1] == "Marfan Syndrome"
        assert names[4] == "Stickler Syndrome"

    def test_ranks_ordered(self):
        raw = {"final_diagnois": RANKED_HEADING_OUTPUT}
        result = parse_deeprare_output(raw)
        ranks = [d["rank"] for d in result["diseases"]]
        assert ranks == [1, 2, 3, 4, 5]

    def test_reasoning_extracted(self):
        raw = {"final_diagnois": RANKED_HEADING_OUTPUT}
        result = parse_deeprare_output(raw)
        assert "joint hypermobility" in result["diseases"][0]["reasoning"]
        assert "Tall stature" in result["diseases"][1]["reasoning"]

    def test_raw_text_preserved(self):
        raw = {"final_diagnois": RANKED_HEADING_OUTPUT}
        result = parse_deeprare_output(raw)
        assert "Ehlers-Danlos" in result["raw_text"]


class TestParseNumberedList:
    def test_fallback_to_numbered(self):
        raw = {"first_round_result": NUMBERED_LIST_OUTPUT}
        result = parse_deeprare_output(raw)
        assert len(result["diseases"]) == 5
        assert result["diseases"][0]["name"] == "Ehlers-Danlos Syndrome"

    def test_ranks_from_numbers(self):
        raw = {"result": NUMBERED_LIST_OUTPUT}
        result = parse_deeprare_output(raw)
        ranks = [d["rank"] for d in result["diseases"]]
        assert ranks == [1, 2, 3, 4, 5]


class TestMalformedOutput:
    def test_empty_raw(self):
        result = parse_deeprare_output({})
        assert result["diseases"] == []
        assert result["raw_text"] == ""

    def test_malformed_text(self):
        raw = {"final_diagnois": MALFORMED_OUTPUT}
        result = parse_deeprare_output(raw)
        assert result["diseases"] == []

    def test_short_text_ignored(self):
        raw = {"final_diagnois": "short"}
        result = parse_deeprare_output(raw)
        assert result["diseases"] == []


class TestConfidenceNormalization:
    def test_sums_to_one(self):
        diseases = [
            {"name": "A", "rank": 1, "reasoning": ""},
            {"name": "B", "rank": 2, "reasoning": ""},
            {"name": "C", "rank": 3, "reasoning": ""},
        ]
        result = normalize_confidence(diseases)
        total = sum(d["confidence"] for d in result)
        assert abs(total - 1.0) < 1e-9

    def test_rank_1_highest(self):
        diseases = [
            {"name": "A", "rank": 1, "reasoning": ""},
            {"name": "B", "rank": 2, "reasoning": ""},
            {"name": "C", "rank": 3, "reasoning": ""},
        ]
        result = normalize_confidence(diseases)
        assert result[0]["confidence"] > result[1]["confidence"]
        assert result[1]["confidence"] > result[2]["confidence"]

    def test_empty_list(self):
        result = normalize_confidence([])
        assert result == []

    def test_single_disease(self):
        diseases = [{"name": "A", "rank": 1, "reasoning": ""}]
        result = normalize_confidence(diseases)
        assert result[0]["confidence"] == 1.0


class TestDiseaseNameResolver:
    def test_unresolved_fallback(self):
        resolver = DiseaseNameResolver()
        result = resolver.resolve("Unknown Disease XYZ")
        assert result.startswith("UNRESOLVED:")

    def test_resolve_all_adds_ids(self):
        resolver = DiseaseNameResolver()
        diseases = [{"name": "Disease A"}, {"name": "Disease B"}]
        resolver.resolve_all(diseases)
        assert all("disease_id" in d for d in diseases)
        assert diseases[0]["disease_id"] == "UNRESOLVED:Disease A"

    def test_with_typo_key(self):
        """Test that final_diagnois (DeepRare's typo) is handled."""
        raw = {"final_diagnois": RANKED_HEADING_OUTPUT}
        result = parse_deeprare_output(raw)
        assert len(result["diseases"]) == 5
