from pathlib import Path
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.ticker import FuncFormatter


def plot_ablation_results(
    input_csv,
    output_png="improved_average_reward_in_memory.png",
    late_training_start=120000,
    late_training_end=200000,
    show=True,
):
    """
    Generate improved ablation comparison plot.

    Args:
        input_csv (str | Path): Path to combined CSV file
        output_png (str | Path): Output image path
        late_training_start (int): Episode where highlighted late-training region begins
        late_training_end (int): Episode where highlighted late-training region ends
        show (bool): Whether to display the plot
    """
    run_columns_preferred = [
        "Base Case",
        "Adversary Budget 50",
        "Adversary Budget 150",
        "Defender Budget 50",
        "Defender Budget 150",
        "Decay 250",
        "Decay 1000",
        "Batch 32",
        "Batch 128",
    ]

    primary_run = "Decay 1000"
    secondary_run = "Defender Budget 150"
    tertiary_run = "Adversary Budget 50"
    direct_labels = [primary_run, secondary_run, tertiary_run]

    display_names = {
        "Base Case": "Base Case",
        "Adversary Budget 50": "Adversary Budget 50",
        "Adversary Budget 150": "Adversary Budget 150",
        "Defender Budget 50": "Defender Budget 50",
        "Defender Budget 150": "Defender Budget 150",
        "Decay 250": "Decay Steps 250",
        "Decay 1000": "Decay Steps 1000",
        "Batch 32": "Batch Size 32",
        "Batch 128": "Batch Size 128",
    }

    df = pd.read_csv(input_csv)

    if "Episodes" in df.columns:
        x = df["Episodes"]
    elif "step" in df.columns:
        x = df["step"]
    else:
        raise ValueError("CSV must contain 'Episodes' or 'step' column.")

    run_columns = [c for c in run_columns_preferred if c in df.columns]
    if not run_columns:
        raise ValueError("No expected run columns found in CSV.")

    final_values = {col: df[col].iloc[-1] for col in run_columns}
    sorted_runs = sorted(run_columns, key=lambda c: final_values[c], reverse=True)

    fig, ax = plt.subplots(figsize=(12.5, 7.2))
    line_handles = {}

    for col in sorted_runs:
        y = df[col]

        linewidth = 2.0
        alpha = 0.9
        marker = None
        zorder = 2

        if col == primary_run:
            linewidth = 3.2
            marker = "o"
            alpha = 1.0
            zorder = 5
        elif col == secondary_run:
            linewidth = 2.8
            alpha = 1.0
            zorder = 4
        elif col == tertiary_run:
            linewidth = 2.6
            alpha = 1.0
            zorder = 4

        handle, = ax.plot(
            x,
            y,
            linewidth=linewidth,
            alpha=alpha,
            marker=marker,
            markersize=4 if marker else None,
            label=display_names.get(col, col),
            zorder=zorder,
        )
        line_handles[col] = handle

    # Highlight only the intended late-stage separation window
    ax.axvspan(
        late_training_start,
        late_training_end,
        alpha=0.08,
        color="gray",
        zorder=0,
    )
    ax.axvline(
        late_training_start,
        linestyle="--",
        linewidth=1.2,
        alpha=0.55,
        color="gray",
    )
    ax.axvline(
        late_training_end,
        linestyle="--",
        linewidth=1.2,
        alpha=0.55,
        color="gray",
    )

    y_top = max(df[col].max() for col in run_columns)
    ax.text(
        (late_training_start + late_training_end) / 2,
        y_top * 0.96,
        "Late-training separation",
        fontsize=10,
        color="dimgray",
        ha="center",
        va="top",
    )

    # Direct labels just outside the right edge
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for col in direct_labels:
        if col not in df.columns:
            continue

        y_last = df[col].iloc[-1]
        ax.text(
            1.01,
            y_last,
            display_names.get(col, col),
            transform=trans,
            fontsize=10,
            va="center",
            ha="left",
            fontweight="bold" if col == primary_run else "normal",
        )

    ax.set_title(
        "Ablation Study Results",
        fontsize=20,
        pad=12,
    )
    ax.set_xlabel("Episodes (thousands)", fontsize=15)
    ax.set_ylabel("Replay Buffer Mean Reward", fontsize=15)

    # Scale x-axis labels to thousands
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{int(val/1000)}"))

    ax.grid(True, linestyle="--", alpha=0.25)

    legend_handles = [line_handles[col] for col in sorted_runs]
    legend_labels = [display_names.get(col, col) for col in sorted_runs]
    ax.legend(
        legend_handles,
        legend_labels,
        title="Runs (ordered by final value)",
        loc="upper left",
        fontsize=11,
        title_fontsize=12,
        frameon=True,
    )

    # Extra right margin for direct labels; no bottom caption margin needed
    plt.subplots_adjust(right=0.80, bottom=0.12)

    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return str(output_png)


def main():
    parser = argparse.ArgumentParser(description="Generate improved ablation plot.")
    parser.add_argument(
        "--input",
        default=None,
        help="Path to combined CSV (default: repo_root/data/combined_ablation_results.csv)",
    )
    parser.add_argument(
        "--output",
        default="improved_average_reward_in_memory.png",
        help="Output PNG file",
    )
    parser.add_argument(
        "--late-start",
        type=int,
        default=120000,
        help="Start episode for highlighted late-training region",
    )
    parser.add_argument(
        "--late-end",
        type=int,
        default=200000,
        help="End episode for highlighted late-training region",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the figure window",
    )
    args = parser.parse_args()

    if args.input is None:
        repo_root = Path(__file__).resolve().parents[1]
        input_csv = repo_root / "data" / "combined_ablation_results.csv"
    else:
        input_csv = Path(args.input)

    plot_ablation_results(
        input_csv=input_csv,
        output_png=args.output,
        late_training_start=args.late_start,
        late_training_end=args.late_end,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()