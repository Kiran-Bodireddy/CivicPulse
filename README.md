# CivicPulse — Reliable Indian Agreement & Contract Auditor

An open-source **Indian Legal-Aid Agreement Auditor** covering **Rental/Tenancy Agreements** and **Employment/Offer/Bond Agreements** using:
1. **Official Indian Statutory Corpus** (India Code Central Acts + Model Tenancy Act, 2021 blueprint + Labour Codes + DPDP Act 2023 + Copyright Act 1957).
2. **Metadata-Filtered Statutory RAG** with automatic Indian State & Domain detection (prevents citing Model Tenancy Act rules in non-adopting states like Maharashtra, Karnataka, or Delhi).
3. **QLoRA SFT + DPO Fine-Tuning Pipeline** targeting `Qwen/Qwen2.5-3B-Instruct` on a free Google Colab T4 GPU (`notebooks/colab_finetune_qwen25_3b.ipynb`).
4. **Layer 4 Deterministic Citation & Quote Verifier** that rejects fabricated section numbers, mismatched state laws, and ungrounded quotes before output reaches the user.

## Quickstart (Local CPU)

Supports **PDF** (digital + scanned via offline RapidOCR), **Word (`.docx`, `.odt`, `.rtf`)**, **Images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`)**, **HTML/JSON/Markdown/Text**, and **`--text "..."`** raw strings.

```powershell
pip install -e ".[dev]"
python -m civicpulse.cli download-statutes
python -m civicpulse.cli ingest-all
python -m civicpulse.cli build-dataset
python -m civicpulse.cli eval
python -m civicpulse.cli audit examples/sample_rental_agreement.txt
python -m civicpulse.cli audit examples/sample_employment_agreement.txt
python -m civicpulse.cli audit --text "1. Post-termination non-compete for 24 months across India."
```

### Launch Web UI or REST API

```powershell
# Fine-tune InLegalBERT locally on CPU (~7 min) and benchmark vs rule baseline
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python -m civicpulse.cli train-cpu --epochs 8

# Interactive Web UI (drag-and-drop PDF, Word, Images, or raw text)
python -m civicpulse.cli ui

# FastAPI REST Server (/health, /audit/text, /audit/file, /statutes/search)
python -m civicpulse.cli serve-api
```

## Ingesting Full Bare Act PDFs (India Code)

Download official Bare Act PDFs from `https://www.indiacode.nic.in` into `data/raw_statutes/` and run:

```powershell
python -m civicpulse.cli ingest data/raw_statutes/indian_contract_act_1872.pdf --act "Indian Contract Act, 1872" --year 1872 --domain employment --domain rental
```

## Fine-Tuning on Google Colab (Free T4 GPU)

1. Run `python -m civicpulse.cli build-dataset` locally to generate `data/training/sft_train.jsonl` and `data/training/dpo_train.jsonl`.
2. Open `notebooks/colab_finetune_qwen25_3b.ipynb` in Google Colab (T4 runtime).
3. Upload the two `.jsonl` files and run all cells to produce the DPO-aligned LoRA adapter.
4. Audit using your fine-tuned adapter:
   ```powershell
   python -m civicpulse.cli audit examples/sample_employment_agreement.txt --adapter-path ./qwen25-3b-indian-legal-dpo
   ```
