"""
CLI for ActiveRareDx.

Commands:
    analyze    - Analyze a patient case
    train      - Train all models
    evaluate   - Evaluate on RareBench
    download   - Download required data
"""

import typer
import asyncio
import json
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

app = typer.Typer(
    name="activeraredx",
    help="ActiveRareDx: GNN + Partial-VAE decision-support for rare disease diagnosis",
)
console = Console()


@app.command()
def analyze(
    hpo: str = typer.Option(..., help="Comma-separated HPO terms"),
    negated: str = typer.Option("", help="Comma-separated negated HPO terms"),
    confidence: float = typer.Option(0.90, help="Coverage confidence level"),
    cost_sensitivity: float = typer.Option(0.3, help="Cost sensitivity (0-1)"),
    checkpoint_dir: str = typer.Option("checkpoints/", help="Checkpoint directory"),
    data_dir: str = typer.Option("data/", help="Data directory"),
    output: str = typer.Option("table", help="Output format: table, json"),
    device: str = typer.Option("cpu", help="Device: cpu or cuda"),
):
    """Analyze a patient case and recommend next diagnostic steps."""
    from activeraredx.pipeline import ActiveRareDxPipeline

    observed = [t.strip() for t in hpo.split(",") if t.strip().startswith("HP:")]
    negated_list = [t.strip() for t in negated.split(",") if t.strip().startswith("HP:")]

    if not observed:
        console.print("[red]Error: No valid HPO terms provided[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]Analyzing {len(observed)} HPO terms...[/bold]")

    pipeline = ActiveRareDxPipeline(
        checkpoint_dir=checkpoint_dir,
        data_dir=data_dir,
        device=device,
        confidence_level=confidence,
        cost_sensitivity=cost_sensitivity,
    )

    request = {
        "patient_id": "cli_patient",
        "observed_phenotypes": observed,
        "negated_phenotypes": negated_list,
    }

    result = asyncio.run(pipeline.analyze(request))

    if output == "json":
        console.print_json(json.dumps(result, default=str, indent=2))
        return

    # Table output
    console.print(Panel("[bold]ActiveRareDx Analysis Results[/bold]"))

    # Differential
    diff_table = Table(title="Differential Diagnosis")
    diff_table.add_column("Rank", style="cyan")
    diff_table.add_column("Disease", style="white")
    diff_table.add_column("Confidence", justify="right")

    for i, d in enumerate(result.get("deeprare_differential", [])[:5]):
        diff_table.add_row(
            str(i + 1),
            d.get("disease_name", d.get("disease_id", "")),
            f"{d.get('confidence', 0):.3f}",
        )
    console.print(diff_table)

    # Next steps
    steps_table = Table(title="Next Best Steps")
    steps_table.add_column("Rank", style="cyan")
    steps_table.add_column("Phenotype")
    steps_table.add_column("Action")
    steps_table.add_column("IG", justify="right")
    steps_table.add_column("Cost", justify="center")
    steps_table.add_column("Equity", justify="center")

    for step in result.get("next_best_steps", []):
        equity_badge = ""
        if step.get("equity_steering_active"):
            equity_badge = "[yellow]STEERED[/yellow]"
        if step.get("equity_category_boost"):
            equity_badge += " [magenta]GAP[/magenta]"

        cost_labels = {0: "Free", 1: "$", 2: "$$", 3: "$$$", 4: "$$$$", 5: "$$$$$"}
        steps_table.add_row(
            str(step.get("rank", 0)),
            step.get("hpo_name", step.get("hpo_id", "")),
            step.get("action_type", ""),
            f"{step.get('ig_combined', 0):.3f}",
            cost_labels.get(step.get("cost_tier", 0), "?"),
            equity_badge or "-",
        )
    console.print(steps_table)

    # Equity summary
    equity = result.get("equity_audit", {})
    console.print(Panel(
        f"[bold]Data Quality:[/bold] {equity.get('data_quality_group', 'N/A')}\n"
        f"[bold]Reconstruction Entropy:[/bold] {equity.get('reconstruction_entropy', 0):.3f}\n"
        f"[bold]Prediction Set Size:[/bold] {result.get('prediction_set', {}).get('set_size', 0)}\n"
        f"[bold]Coverage Guarantee:[/bold] {result.get('prediction_set', {}).get('coverage_guarantee', 0):.0%}\n"
        f"\n{equity.get('interpretation', '')}",
        title="Equity & Data Quality",
    ))

    steering = equity.get("steering_summary", {})
    if steering.get("active"):
        console.print(f"[yellow]{steering.get('summary', '')}[/yellow]")


@app.command()
def train(
    data_dir: str = typer.Option("data/", help="Data directory"),
    output_dir: str = typer.Option("checkpoints/", help="Output directory"),
    device: str = typer.Option("cuda", help="Device: cpu or cuda"),
    gnn_epochs: int = typer.Option(50, help="GNN training epochs"),
    vae_epochs: int = typer.Option(100, help="VAE training epochs"),
):
    """Train all ActiveRareDx models."""
    import subprocess
    import sys

    cmd = [
        sys.executable, "training/train_all.py",
        "--data-dir", data_dir,
        "--output-dir", output_dir,
        "--device", device,
        "--gnn-epochs", str(gnn_epochs),
        "--vae-epochs", str(vae_epochs),
    ]
    console.print(f"[bold]Running:[/bold] {' '.join(cmd)}")
    subprocess.run(cmd)


@app.command()
def evaluate(
    checkpoint_dir: str = typer.Option("checkpoints/", help="Checkpoint directory"),
    dataset: str = typer.Option("rarebench", help="Evaluation dataset"),
    output_dir: str = typer.Option("evaluation/results/", help="Results output directory"),
):
    """Evaluate models on RareBench."""
    import subprocess
    import sys

    cmd = [
        sys.executable, "evaluation/run_rarebench_eval.py",
        "--checkpoint-dir", checkpoint_dir,
        "--output", output_dir,
    ]
    console.print(f"[bold]Running evaluation...[/bold]")
    subprocess.run(cmd)


@app.command()
def download_data(
    output: str = typer.Option("data/", help="Output directory"),
):
    """Download all required datasets."""
    import subprocess

    console.print("[bold]Downloading ActiveRareDx data...[/bold]")
    subprocess.run(["bash", "data/download.sh"])


if __name__ == "__main__":
    app()
