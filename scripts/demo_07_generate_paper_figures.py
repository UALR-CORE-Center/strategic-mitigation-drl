from pathlib import Path
import argparse

REPO_ROOT = Path(__file__).resolve().parents[1]

def run(
    generate_ablation=True,
):
    """
    Demo: regenerate paper figures used in the repo artifact.
    """
    outputs = []

    if generate_ablation:
        from src.figures.ablation_figure_creator import plot_ablation_results

        input_csv = REPO_ROOT / "data" / "combined_ablation_results.csv"
        output_png = REPO_ROOT / "results" / "figures" / "ablation_study_results.png"
        output_png.parent.mkdir(parents=True, exist_ok=True)

        plot_ablation_results(
            input_csv=input_csv,
            output_png=output_png,
            show=False,
        )
        outputs.append(str(output_png))

    return {
        "status": "ok",
        "step": "paper_figure_generation",
        "outputs": outputs,
    }

def main():
    parser = argparse.ArgumentParser(description="Generate paper figures for reviewer demo.")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    print(run(generate_ablation=not args.skip_ablation))

if __name__ == "__main__":
    main()