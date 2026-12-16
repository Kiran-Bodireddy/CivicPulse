"""Rich Typer CLI for CivicPulse Indian Agreement Auditor."""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from civicpulse.auditor import AgreementAuditor, HFLoraAnalyzer, InLegalBERTAnalyzer
from civicpulse.eval import evaluate_auditor
from civicpulse.statutes.downloader import download_all_statutes
from civicpulse.statutes.ingest import ingest_all_from_manifest, ingest_bare_act_file
from civicpulse.statutes.seed_corpus import export_seed_corpus
from civicpulse.training.dataset_builder import build_datasets
from civicpulse.training.inlegalbert_trainer import DEFAULT_CPU_MODEL_DIR, train_inlegalbert_cpu

app = typer.Typer(help="CivicPulse: Reliable Indian Agreement & Contract Auditor")
console = Console()


@app.command()
def audit(
    file: Optional[Path] = typer.Argument(
        None,
        exists=True,
        help="Path to agreement file (.pdf, .docx, .odt, .rtf, .html, .png/.jpg, .txt, .md)",
    ),
    text: Optional[str] = typer.Option(None, "--text", help="Raw agreement text instead of a file"),
    domain: Optional[str] = typer.Option(None, help="Override domain: rental | employment"),
    state: Optional[str] = typer.Option(None, help="Override Indian state (e.g., uttar pradesh)"),
    adapter_path: Optional[str] = typer.Option(
        None, help="Optional path to fine-tuned Qwen2.5-3B LoRA adapter"
    ),
    inlegalbert_path: Optional[Path] = typer.Option(
        None, help="Optional path to CPU-trained InLegalBERT model dir"
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Show per-page clause score logs"),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON report"),
) -> None:
    """Audit an Indian rental or employment agreement from PDF, Word, image, or raw text."""
    if verbose:
        logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    if file is None and not text:
        console.print("[red]Provide either a file path or --text '...'[/red]")
        raise typer.Exit(code=2)

    analyzer = None
    if adapter_path:
        analyzer = HFLoraAnalyzer(adapter_path)
    elif inlegalbert_path:
        analyzer = InLegalBERTAnalyzer(inlegalbert_path)
    elif DEFAULT_CPU_MODEL_DIR.exists():
        analyzer = InLegalBERTAnalyzer(DEFAULT_CPU_MODEL_DIR)

    auditor = AgreementAuditor(analyzer=analyzer)
    if file is not None:
        report = auditor.audit_file(file, domain_override=domain, state_override=state)
    else:
        report = auditor.audit_text(text or "", domain_override=domain, state_override=state)

    if json_out:
        console.print_json(report.model_dump_json(indent=2))
        return

    console.print(
        Panel.fit(
            f"[bold]Source:[/bold] {report.source_format} | "
            f"[bold]Domain:[/bold] {report.agreement_domain} | "
            f"[bold]Jurisdiction:[/bold] {report.active_jurisdiction} | "
            f"[bold]Overall Risk:[/bold] {report.overall_risk.value}\n"
            f"[bold]RAG Source:[/bold] {report.active_rag_source}\n"
            f"[bold]Citation Validity:[/bold] {report.citation_validity_rate:.0%} | "
            f"[bold]Quote Grounding:[/bold] {report.quote_grounding_rate:.0%}",
            title="CivicPulse Legal-Aid Audit",
        )
    )
    for note in report.ingestion_notes:
        console.print(f"[cyan]Ingestion:[/cyan] {note}")
    for warn in report.jurisdiction_warnings:
        console.print(f"[yellow]Jurisdiction Note:[/yellow] {warn}")

    if report.page_summaries:
        ptable = Table(title="Page-by-Page Risk Triage (Clause-Max)", show_header=True, header_style="bold magenta")
        ptable.add_column("Page", width=8)
        ptable.add_column("Risk", width=9)
        ptable.add_column("Max Score", width=10)
        ptable.add_column("Trigger Clauses")
        for ps in report.page_summaries:
            ptable.add_row(
                f"Page {ps.page_number}",
                ps.overall_risk.value,
                f"{ps.max_risk_score:.2f}",
                ", ".join(ps.top_trigger_clause_ids) or "None",
            )
        console.print(ptable)

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Clause", width=8)
    table.add_column("Risk", width=9)
    table.add_column("Issue & Plain English")
    table.add_column("Verified Citations")

    for finding in report.findings:
        cits_str = ", ".join(
            f"{c.act} §{c.section} ({'OK' if c.verified else 'REJECTED'})"
            for c in finding.citations
        ) or (finding.abstention_reason or "None")
        body = f"[bold]{finding.issue_summary}[/bold]\n{finding.plain_english}"
        if finding.suggested_redline:
            body += f"\n[green]Redline:[/green] {finding.suggested_redline}"
        table.add_row(finding.clause_id, finding.risk_level.value, body, cits_str)

    console.print(table)


@app.command("ingest-all")
def ingest_all() -> None:
    """Ingest downloaded kanoonhq Parquet + PRS Bare Act PDFs into indian_statutes.jsonl."""
    summary = ingest_all_from_manifest()
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Act")
    table.add_column("Sections Ingested", justify="right")
    total = 0
    for act_name, count in summary.items():
        table.add_row(act_name, str(count))
        total += count
    console.print(table)
    console.print(f"[green]Total sections ingested across manifests: {total}[/green]")
    console.print(f"\n[dim]{report.disclaimer}[/dim]")


@app.command("seed-statutes")
def seed_statutes() -> None:
    """Export the curated Central + Model Tenancy Act statutory corpus to JSONL."""
    path = export_seed_corpus()
    console.print(f"[green]Exported statutory corpus -> {path}[/green]")


@app.command("download-statutes")
def download_statutes(
    overwrite: bool = typer.Option(False, help="Re-download PDFs even if cached locally"),
) -> None:
    """Download official Indian Bare Act PDFs from sources.json into data/raw_statutes/."""
    results = download_all_statutes(overwrite=overwrite)
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Act")
    table.add_column("Status", width=12)
    table.add_column("Details")
    for res in results:
        detail = str(res.path) if res.path else (res.error or "Unknown error")
        color = "green" if res.status in ("downloaded", "cached") else "red"
        table.add_row(res.act, f"[{color}]{res.status}[/{color}]", detail)
    console.print(table)


@app.command("ingest-all")
def ingest_all() -> None:
    """Ingest downloaded kanoonhq Parquet + PRS Bare Act PDFs into indian_statutes.jsonl."""
    summary = ingest_all_from_manifest()
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Act")
    table.add_column("Sections Ingested", justify="right")
    total = 0
    for act_name, count in summary.items():
        table.add_row(act_name, str(count))
        total += count
    console.print(table)
    console.print(f"[green]Total sections ingested across manifests: {total}[/green]")


@app.command()
def ingest(
    file: Path = typer.Argument(..., exists=True, help="Official India Code Bare Act PDF or .txt"),
    act: str = typer.Option(..., help="Official Act name (e.g., 'Indian Contract Act, 1872')"),
    year: int = typer.Option(..., help="Year of enactment"),
    jurisdiction: str = typer.Option("Central", help="Central | Central-Model | State"),
    state: Optional[str] = typer.Option(None, help="State name if jurisdiction=State"),
    domain: list[str] = typer.Option(["general"], help="Domains: rental, employment, general"),
) -> None:
    """Ingest a Bare Act PDF/text into the section-level statutory corpus."""
    count = ingest_bare_act_file(
        file_path=file,
        act=act,
        year=year,
        jurisdiction=jurisdiction,
        state=state,
        domains=domain,
    )
    console.print(f"[green]Ingested {count} sections from {act}.[/green]")


@app.command("build-dataset")
def build_dataset_cmd() -> None:
    """Generate grounded SFT, DPO, and held-out eval JSONL files."""
    paths = build_datasets()
    for name, path in paths.items():
        console.print(f"[green]{name.upper()} dataset -> {path}[/green]")


@app.command("eval")
def eval_cmd(
    inlegalbert_path: Optional[Path] = typer.Option(
        None, help="Optional CPU-trained InLegalBERT model dir to evaluate"
    ),
) -> None:
    """Run the held-out reliability benchmark (citation validity, abstention, recall)."""
    target_dir = inlegalbert_path or (
        DEFAULT_CPU_MODEL_DIR if DEFAULT_CPU_MODEL_DIR.exists() else None
    )
    baseline = evaluate_auditor(AgreementAuditor())
    _print_eval_panel("RuleAssistedAnalyzer Baseline", baseline)
    if target_dir is not None:
        bert_metrics = evaluate_auditor(AgreementAuditor(analyzer=InLegalBERTAnalyzer(target_dir)))
        _print_eval_panel(f"Fine-Tuned InLegalBERT ({target_dir.name})", bert_metrics)


def _print_eval_panel(title: str, metrics) -> None:
    console.print(
        Panel.fit(
            f"Cases: {metrics.total_cases}\n"
            f"Risk Accuracy: {metrics.risk_accuracy:.1%}\n"
            f"Abstention Accuracy: {metrics.abstention_accuracy:.1%}\n"
            f"Citation Validity Rate: {metrics.citation_validity_rate:.1%}\n"
            f"Expected Citation Recall: {metrics.expected_citation_recall:.1%}\n"
            f"Quote Grounding Rate: {metrics.quote_grounding_rate:.1%}",
            title=title,
        )
    )


@app.command("train-cpu")
def train_cpu(
    epochs: int = typer.Option(6, help="Number of training epochs on local CPU"),
    batch_size: int = typer.Option(16, help="Mini-batch size"),
    output_dir: Path = typer.Option(DEFAULT_CPU_MODEL_DIR, help="Output directory for model"),
) -> None:
    """Fine-tune law-ai/InLegalBERT locally on CPU and benchmark against baseline."""
    console.print("[cyan]Fine-tuning law-ai/InLegalBERT locally on CPU...[/cyan]")
    res = train_inlegalbert_cpu(output_dir=output_dir, epochs=epochs, batch_size=batch_size)
    console.print(
        f"[green]Training finished in {res.elapsed_seconds}s | "
        f"samples={res.train_samples} | final_loss={res.final_loss} | saved={res.output_dir}[/green]"
    )
    baseline = evaluate_auditor(AgreementAuditor())
    bert_metrics = evaluate_auditor(AgreementAuditor(analyzer=InLegalBERTAnalyzer(res.output_dir)))
    _print_eval_panel("RuleAssistedAnalyzer Baseline", baseline)
    _print_eval_panel("Fine-Tuned InLegalBERT (Local CPU)", bert_metrics)


@app.command("serve-api")
def serve_api(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Launch the FastAPI REST server."""
    import uvicorn

    uvicorn.run("civicpulse.app_api:app", host=host, port=port, reload=False)


@app.command("ui")
def launch_ui(
    port: int = typer.Option(8501, help="Streamlit port"),
) -> None:
    """Launch the Streamlit Web UI for uploading and auditing agreements."""
    ui_path = Path(__file__).resolve().parent / "ui.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(ui_path), "--server.port", str(port)],
        check=True,
    )


if __name__ == "__main__":
    app()
