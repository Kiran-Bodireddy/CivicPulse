"""Training prompt formatting and grounded SFT/DPO dataset generation."""

from .dataset_builder import build_datasets
from .prompts import SYSTEM_PROMPT, format_audit_prompt

__all__ = ["SYSTEM_PROMPT", "build_datasets", "format_audit_prompt"]
