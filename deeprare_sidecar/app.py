"""
DeepRare Sidecar — FastAPI wrapper around DeepRare's make_diagnosis().

Loads all of DeepRare's heavyweight resources (BERT models, Orphanet DB,
similar-case embeddings, LLM handlers) once at startup, then exposes a
simple HTTP endpoint that constructs a patient from HPO terms and runs
the full agentic diagnostic pipeline.
"""

import sys
import os
import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from argparse import Namespace

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Any, Dict

logger = logging.getLogger("deeprare_sidecar")

# ── Add DeepRare to Python path ──
DEEPRARE_ROOT = Path(__file__).resolve().parent.parent / "DeepRare"
sys.path.insert(0, str(DEEPRARE_ROOT))
os.chdir(str(DEEPRARE_ROOT))  # DeepRare uses relative paths like ./database/

# ── Global state loaded at startup ──
_state: Dict[str, Any] = {}
_ready = False


class DiagnoseRequest(BaseModel):
    hpo_terms: List[str] = Field(..., min_length=1)
    top_k: int = 5


class DiagnoseResponse(BaseModel):
    result: Dict[str, Any]
    status: str = "ok"


def _build_args() -> Namespace:
    """Build a DeepRare-compatible args namespace from env vars."""
    args = Namespace(
        # LLM config
        model=os.environ.get("DEEPRARE_LLM", "openai"),
        openai_apikey=os.environ.get("OPENAI_API_KEY", ""),
        openai_model=os.environ.get("DEEPRARE_OPENAI_MODEL", "gpt-4o"),
        claude_apikey=os.environ.get("ANTHROPIC_API_KEY", ""),
        claude_model=os.environ.get("DEEPRARE_CLAUDE_MODEL", "claude-3-7-sonnet-20250219"),
        gemini_apikey=os.environ.get("GEMINI_API_KEY", ""),
        gemini_model="",
        deepseek_apikey="",
        deepseek_model="",
        # Database paths (relative to DeepRare root)
        orphanetPath="./database/orpha_disorders_HP_map.json",
        orpha_concept2id="./database/orpha_concept2id.json",
        orpha_checkpoints="./database/embeds_concept.pt",
        phenotype_mapping="./database/phenotype_mapping.json",
        disease_mapping="./database/disease_mapping.json",
        orpha_omim="./database/orpha2omim.json",
        orpha_name="./database/orpha2name.json",
        similar_case_path="./database/RDS_embeddings.csv",
        bert_model="FremyCompany/BioLORD-2023-C",
        retrieval_model="ncbi/MedCPT-Cross-Encoder",
        # Search config
        search_engine=os.environ.get("DEEPRARE_SEARCH_ENGINE", "duckduckgo"),
        chrome_driver=os.environ.get("CHROMEDRIVER_PATH", "/usr/local/bin/chromedriver"),
        screenshots=False,
        visualize=False,
        gene=False,
        # Dataset (not used for sidecar, but required by some code paths)
        dataset_name="HMS",
        dataset_path="chenxz/RareBench",
        results_folder="./sidecar_results/",
        exomiser_jar="./exomiser-cli-14.1.0/exomiser-cli-14.1.0.jar",
        exomiser_save_path="exomiser_results/",
    )
    import torch
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.results_folder, exist_ok=True)
    os.makedirs(os.path.join(args.results_folder, "tmp"), exist_ok=True)
    return args


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all DeepRare resources on startup."""
    global _ready, _state
    try:
        print("Loading DeepRare resources (this may take a few minutes)...")
        args = _build_args()

        # Verify database exists
        if not Path(args.orphanetPath).exists():
            print("DeepRare database not found at %s", args.orphanetPath)
            print("Run: huggingface-cli download Angelakeke/DeepRare --repo-type=dataset --local-dir ./DeepRare/database")
            yield
            return

        import torch
        import pandas as pd
        from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification
        from utils import get_disease_embeddings
        from data import RarePrompt
        from api.interface import Openai_api

        # Patch out Selenium — not available locally, not needed for core diagnosis.
        import tools.page_fetch as _pf
        _pf.get_via_selenium = lambda args, url: ""
        import tools.web_search as _ws
        _ws.BingSearchTool = lambda *a, **kw: "Bing search unavailable (no ChromeDriver)"

        # Fix DuckDuckGoSearchTool signature mismatch:
        # diagnosis.py calls: DuckDuckGoSearchTool(args, query, mini_handler, read_content=True, ...)
        # web_search.py expects: DuckDuckGoSearchTool(args, query, read_content=True, ..., mini_handler=None)
        _orig_ddg = _ws.DuckDuckGoSearchTool
        def _fixed_ddg(args, query, mini_handler_or_read=None, **kw):
            if callable(mini_handler_or_read):
                kw["mini_handler"] = mini_handler_or_read
            elif mini_handler_or_read is not None:
                kw["read_content"] = mini_handler_or_read
            return _orig_ddg(args, query, **kw)
        _ws.DuckDuckGoSearchTool = _fixed_ddg

        # Import diagnosis now so patches apply to its module-level bindings
        import diagnosis as _diag
        _diag.DuckDuckGoSearchTool = _fixed_ddg
        _diag.BingSearchTool = _ws.BingSearchTool

        # Load BERT + retrieval models
        print("Loading BioLORD BERT model...")
        eval_model = AutoModel.from_pretrained(args.bert_model)
        eval_tokenizer = AutoTokenizer.from_pretrained(args.bert_model)

        print("Loading MedCPT retrieval model...")
        retr_model = AutoModelForSequenceClassification.from_pretrained(args.retrieval_model)
        retr_tokenizer = AutoTokenizer.from_pretrained(args.retrieval_model)

        # Load Orphanet data (lightweight — just JSON files from database/)
        print("Loading Orphanet data...")
        rare_prompt = RarePrompt()
        with open(args.orphanetPath, "r", encoding="utf-8-sig") as f:
            orphanet_data = json.load(f)
        with open(args.orpha_concept2id, "r", encoding="utf-8-sig") as f:
            concept2id = json.load(f)
        with open(args.orpha_omim, "r", encoding="utf-8-sig") as f:
            orpha2omim = json.load(f)

        # Load disease embeddings
        print("Loading disease embeddings...")
        embeds_disease = get_disease_embeddings(args, eval_model, eval_tokenizer, concept2id)

        # Load similar cases (only RDS_embeddings.csv from database/)
        print("Loading similar case embeddings...")
        similar_cases = pd.read_csv(args.similar_case_path)[
            ["_id", "case_report", "embedding", "diagnosis"]
        ]
        similar_cases["data_source"] = "PubMed_cases"
        similar_cases = similar_cases[similar_cases["embedding"].notna()]
        print("Loaded %d similar cases.", len(similar_cases))

        # Set up LLM handlers
        print("Setting up LLM handler (%s)...", args.model)
        if args.model == "openai":
            from api.interface import Openai_api as HandlerClass
            handler = HandlerClass(args.openai_apikey, args.openai_model)
        elif args.model == "claude":
            from api.interface import claude_api as HandlerClass
            handler = HandlerClass(args.claude_apikey, args.claude_model)
        else:
            handler = Openai_api(args.openai_apikey, args.openai_model)

        # OpenAI is always needed for mini_completion + embeddings
        openai_handler = Openai_api(args.openai_apikey, args.openai_model)
        mini_handler = openai_handler.mini_completion
        embedding_handler = openai_handler.get_embedding

        # Load phenotype mapping for HPO ID -> name resolution
        phenotype_mapping = json.load(open(args.phenotype_mapping, "r", encoding="utf-8-sig"))

        _state = {
            "args": args,
            "rare_prompt": rare_prompt,
            "orphanet_data": orphanet_data,
            "concept2id": concept2id,
            "orpha2omim": orpha2omim,
            "similar_cases": similar_cases,
            "embeds_disease": embeds_disease,
            "eval_model": eval_model,
            "eval_tokenizer": eval_tokenizer,
            "retr_model": retr_model,
            "retr_tokenizer": retr_tokenizer,
            "handler": handler,
            "mini_handler": mini_handler,
            "embedding_handler": embedding_handler,
            "phenotype_mapping": phenotype_mapping,
        }
        _ready = True
        print("DeepRare sidecar ready.")

    except Exception as e:
        print("Failed to load DeepRare: %s", e)

    yield


app = FastAPI(title="DeepRare Sidecar", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "deeprare_loaded": _ready}


@app.post("/api/diagnose", response_model=DiagnoseResponse)
async def diagnose(req: DiagnoseRequest):
    if not _ready:
        raise HTTPException(503, "DeepRare models not loaded")

    try:
        from diagnosis import make_diagnosis

        s = _state
        phenotype_mapping = s["phenotype_mapping"]

        # Convert HPO IDs to phenotype names using DeepRare's mapping
        phenotype_names = [
            phenotype_mapping.get(hpo_id, hpo_id)
            for hpo_id in req.hpo_terms
        ]
        valid_ids = [
            hpo_id for hpo_id in req.hpo_terms
            if hpo_id in phenotype_mapping
        ]

        phenotype_text = ", ".join(phenotype_names)

        # Construct patient tuple in DeepRare's expected format:
        # (phenotype_text, golden_diagnosis, phenotype_names_list, phenotype_ids_list)
        patient = (phenotype_text, "unknown", phenotype_names, valid_ids)

        result = make_diagnosis(
            s["args"], 0, patient, s["rare_prompt"],
            s["orphanet_data"], s["concept2id"], s["orpha2omim"],
            s["similar_cases"], s["embeds_disease"],
            s["eval_model"], s["eval_tokenizer"],
            s["retr_model"], s["retr_tokenizer"],
            s["handler"], s["mini_handler"], s["embedding_handler"],
        )

        return DiagnoseResponse(result=result, status="ok")

    except Exception as e:
        print("DeepRare diagnosis failed")
        raise HTTPException(500, f"Diagnosis failed: {e}")
