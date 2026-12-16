"""Merge the fine-tuned Qwen2.5-3B LoRA adapter and prepare an Ollama Modelfile."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from civicpulse.config import BASE_MODEL_ID, PROJECT_ROOT

DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "qwen25-3b-indian-legal-dpo"
DEFAULT_MERGED_DIR = PROJECT_ROOT / "models" / "civicpulse-qwen25-3b-merged"
DEFAULT_OLLAMA_MODEL = "civicpulse-qwen"


def merge_lora_adapter(
    adapter_dir: Path | str = DEFAULT_ADAPTER_DIR,
    merged_dir: Path | str = DEFAULT_MERGED_DIR,
    base_model_id: str = BASE_MODEL_ID,
) -> Path:
    """Merge the PEFT LoRA weights into the base Qwen2.5-3B model on CPU."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_path = Path(adapter_dir)
    out_path = Path(merged_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_path))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(out_path, safe_serialization=True)
    tokenizer.save_pretrained(out_path)
    return out_path


def write_ollama_modelfile(
    merged_dir: Path | str = DEFAULT_MERGED_DIR,
    modelfile_path: Path | str | None = None,
) -> Path:
    """Write a Qwen2.5 ChatML Modelfile supporting /api/chat (.Messages) and /api/generate."""
    resolved_merged = Path(merged_dir).resolve()
    target = Path(modelfile_path) if modelfile_path else resolved_merged / "Modelfile"
    content = (
        f"FROM {resolved_merged.as_posix()}\n"
        'TEMPLATE """{{- if .Messages }}\n'
        '{{- if .System }}<|im_start|>system\n'
        '{{ .System }}<|im_end|>\n'
        '{{ end }}\n'
        '{{- range $i, $_ := .Messages }}\n'
        '{{- $last := eq (len (slice $.Messages $i)) 1 -}}\n'
        '{{- if eq .Role "system" }}<|im_start|>system\n'
        '{{ .Content }}<|im_end|>\n'
        '{{ else if eq .Role "user" }}<|im_start|>user\n'
        '{{ .Content }}<|im_end|>\n'
        '{{ else if eq .Role "assistant" }}<|im_start|>assistant\n'
        '{{ .Content }}{{ if not $last }}<|im_end|>\n'
        '{{ end }}\n'
        '{{- end }}\n'
        '{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant\n'
        '{{ end }}\n'
        '{{- end }}\n'
        '{{- else }}\n'
        '{{- if .System }}<|im_start|>system\n'
        '{{ .System }}<|im_end|>\n'
        '{{ end }}{{ if .Prompt }}<|im_start|>user\n'
        '{{ .Prompt }}<|im_end|>\n'
        '{{ end }}<|im_start|>assistant\n'
        '{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}"""\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "PARAMETER temperature 0\n"
        "PARAMETER num_ctx 1536\n"
        "PARAMETER num_thread 8\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge CivicPulse LoRA adapter for Ollama Q4_K_M export.")
    parser.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR))
    parser.add_argument("--merged-dir", default=str(DEFAULT_MERGED_DIR))
    parser.add_argument("--base-model", default=BASE_MODEL_ID)
    args = parser.parse_args()

    out_dir = merge_lora_adapter(
        adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir,
        base_model_id=args.base_model,
    )
    mf = write_ollama_modelfile(out_dir)
    print(f"Merged model saved to: {out_dir}")
    print(f"Modelfile written to:  {mf}")


if __name__ == "__main__":
    main()
