"""Project-wide paths and configuration constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_STATUTES_DIR = DATA_DIR / "raw_statutes"
STATUTES_JSONL = DATA_DIR / "statutes" / "indian_statutes.jsonl"
TRAINING_DIR = DATA_DIR / "training"
DEFAULT_CPU_MODEL_DIR = PROJECT_ROOT / "models" / "inlegalbert-indian-auditor"

SUPPORTED_DOMAINS = ("rental", "employment", "general")

MTA_ADOPTED_STATES = frozenset({
    "uttar pradesh",
    "assam",
    "tamil nadu",
    "andhra pradesh",
})

LEGACY_RENT_STATES = {
    "maharashtra": "Maharashtra Rent Control Act, 1999",
    "karnataka": "Karnataka Rent Act, 2001",
    "delhi": "Delhi Rent Control Act, 1958",
    "west bengal": "West Bengal Premises Tenancy Act, 1997",
    "gujarat": "Gujarat Rents, Hotel and Lodging House Rates Control Act, 1947",
    "telangana": "Telangana Buildings (Lease, Rent and Eviction) Control Act, 1960",
}

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

LEGAL_DISCLAIMER = (
    "DISCLAIMER: This automated audit is for legal literacy and clause triage under "
    "Indian Central Acts and the Model Tenancy Act (2021) blueprint. It does not "
    "constitute formal legal advice or create an advocate-client relationship. "
    "State-specific stamp duties, Shops & Establishments rules, and Rent Control Acts "
    "must be verified with a qualified Indian advocate."
)
