"""
Main evaluation runner for the AGI Cognitive Hackathon — Attention Track.

Usage:
    python run_evaluation.py                        # run with phi3:mini (default)
    python run_evaluation.py --model llama3.1:8b   # use a different model
    python run_evaluation.py --mock                 # use mock runner (no Ollama needed)
    python run_evaluation.py --all-models          # run all available models
    python run_evaluation.py --plots-only          # only generate plots from existing results
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


def run(model_name: str, mock: bool = False):
    print(f"\n{'='*60}")
    print(f"  AGI Attention Evaluation — Model: {model_name}")
    print(f"{'='*60}\n")

    from src.pipeline import EvaluationPipeline
    if mock:
        from src.models.ollama_runner import MockRunner
        pipeline = EvaluationPipeline(model_name=model_name)
        pipeline.runner = MockRunner(model_name)
    else:
        pipeline = EvaluationPipeline(model_name=model_name)

    report = pipeline.run_all(data_dir="data")

    print(f"\n{'='*60}")
    print(f"  RESULTS for {model_name}")
    print(f"{'='*60}")
    print(f"  Attention Alignment Index (AAI) : {report.aai:.4f}")
    print(f"  Mean JS Divergence              : {report.mean_js:.4f}")
    print(f"  Mean Spearman rho               : {report.mean_spearman:.4f}")
    print(f"  Mean ARS                        : {report.mean_ars:.4f}")
    print(f"  Total samples evaluated         : {report.n_total_samples}")
    print(f"\n  Per-probe breakdown:")
    for probe, summary in report.probe_summaries.items():
        print(f"    {probe:12s} | ARS={summary.mean_ars:.3f} | JS={summary.mean_js:.3f} | rho={summary.mean_spearman:.3f} | n={summary.n_samples}")
    print(f"{'='*60}\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="AGI Attention Evaluation Suite")
    parser.add_argument("--model", default="phi3:mini", help="Ollama model name")
    parser.add_argument("--mock", action="store_true", help="Use mock runner (no Ollama)")
    parser.add_argument("--all-models", action="store_true", help="Run all available models")
    parser.add_argument("--plots-only", action="store_true", help="Only generate plots")
    parser.add_argument("--generate-data", action="store_true", help="Regenerate datasets")
    args = parser.parse_args()

    # Optionally regenerate datasets
    if args.generate_data:
        print("Generating datasets...")
        import subprocess
        subprocess.run([sys.executable, "data/generate_datasets.py"], check=True)

    # Generate plots from existing results
    if args.plots_only:
        from src.visualization.plots import generate_all_plots
        generate_all_plots()
        return

    # Generate datasets if they don't exist
    from pathlib import Path
    if not (Path("data/selective/stimuli.json")).exists():
        print("Datasets not found. Generating...")
        import subprocess
        subprocess.run([sys.executable, "data/generate_datasets.py"], check=True)

    # Run evaluations
    if args.all_models:
        from src.models.ollama_runner import OllamaRunner
        runner = OllamaRunner()
        if runner.is_available():
            models = runner.list_local_models()
            if not models:
                print("No models found in Ollama. Pull models first:")
                print("  ollama pull phi3:mini")
                print("  ollama pull llama3.1:8b")
                print("  ollama pull mistral:7b")
                return
        else:
            print("Ollama not available. Using mock runner.")
            models = ["phi3:mini"]
            args.mock = True

        for model in models:
            run(model, mock=args.mock)
    else:
        run(args.model, mock=args.mock)

    # Generate plots after all runs
    print("\nGenerating visualization plots...")
    from src.visualization.plots import generate_all_plots
    generate_all_plots()
    print("\nDone! Check results/ for JSON reports and results/plots/ for visualizations.")


if __name__ == "__main__":
    main()
