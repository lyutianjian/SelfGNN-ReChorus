#!/usr/bin/env python3
"""Parse ReChorus logs, visualize metrics, and emit a markdown summary."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


LOG_ROOT = Path(__file__).parent / "logs"
RESULTS_DIR = Path(__file__).parent / "results"


@dataclass
class LogRecord:
    model: str
    dataset: str
    hr10: float
    ndcg10: float
    path: Path
    mtime: float


METRIC_PATTERN = re.compile(r"HR@10\s*[:=]\s*([-+]?\d*\.\d+(?:[eE][-+]?\d+)?)")
NDCG_PATTERN = re.compile(r"NDCG@10\s*[:=]\s*([-+]?\d*\.\d+(?:[eE][-+]?\d+)?)")


def iter_log_files(log_dir: Path) -> Iterable[Path]:
    """Yield all candidate log files under ``log_dir``."""

    patterns = ("**/*.log", "**/*.txt")
    for pattern in patterns:
        for path in log_dir.rglob(pattern):
            if path.is_file():
                yield path


def parse_model_dataset(path: Path) -> Tuple[str | None, str | None]:
    """Extract model and dataset from a ReChorus-style filename."""

    # Typical: LightGCN__MovieLens_1M__0__lr=0.001__....txt
    parts = path.stem.split("__")
    if len(parts) >= 2:
        return parts[0], parts[1]

    # Fallback: model_dataset_timestamp.log
    fallback = path.stem.split("_")
    if len(fallback) >= 2:
        return fallback[0], fallback[1]

    return None, None


def extract_metrics(path: Path) -> Tuple[float | None, float | None]:
    """Return the last HR@10 and NDCG@10 found in the file."""

    content = path.read_text(encoding="utf-8", errors="ignore")
    hr_matches = METRIC_PATTERN.findall(content)
    ndcg_matches = NDCG_PATTERN.findall(content)

    if not hr_matches or not ndcg_matches:
        return None, None

    return float(hr_matches[-1]), float(ndcg_matches[-1])


def collect_latest_records(log_dir: Path) -> List[LogRecord]:
    """Collect the newest log per (model, dataset) pair."""

    newest: Dict[Tuple[str, str], LogRecord] = {}

    for path in iter_log_files(log_dir):
        model, dataset = parse_model_dataset(path)
        if not model or not dataset:
            continue

        hr10, ndcg10 = extract_metrics(path)
        if hr10 is None or ndcg10 is None:
            continue

        mtime = path.stat().st_mtime
        key = (model, dataset)
        if key not in newest or mtime > newest[key].mtime:
            newest[key] = LogRecord(model, dataset, hr10, ndcg10, path, mtime)

    return list(newest.values())


def format_improvement(df: pd.DataFrame) -> pd.DataFrame:
    """Add Improvement (%) column relative to a dataset-specific baseline."""

    def _apply(group: pd.DataFrame) -> pd.DataFrame:
        if "LightGCN" in group["Model"].values:
            base = group.loc[group["Model"] == "LightGCN", "HR@10"].iloc[0]
        else:
            base = group["HR@10"].iloc[0]

        if base <= 0:
            group["Improvement"] = "-"
            return group

        improvement = (group["HR@10"] - base) / base * 100
        group["Improvement"] = improvement.map(lambda x: f"{x:.2f}%")
        return group

    ordered = df.sort_values(["Dataset", "Model"]).reset_index(drop=True)
    return ordered.groupby("Dataset", group_keys=False).apply(_apply)


def build_markdown_table(df: pd.DataFrame) -> str:
    """Create a markdown table string from the dataframe."""

    headers = "| Dataset | Model | HR@10 | NDCG@10 | Improvement |"
    divider = "|---|---|---|---|---|"

    lines = [headers, divider]
    for _, row in df.iterrows():
        hr = f"{row['HR@10']:.4f}"
        ndcg = f"{row['NDCG@10']:.4f}"
        imp = row.get("Improvement", "-") or "-"
        lines.append(f"| {row['Dataset']} | {row['Model']} | {hr} | {ndcg} | {imp} |")

    return "\n".join(lines)


def annotate_bars(ax, bars):
    """Label bars with numeric values."""

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def plot_dataset(df: pd.DataFrame, dataset: str, output_dir: Path) -> None:
    """Save grouped bar charts for one dataset."""

    subset = df[df["Dataset"] == dataset].sort_values("Model")
    if subset.empty:
        return

    sns.set_style("whitegrid")
    palette = sns.color_palette("colorblind", 2)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(subset))
    width = 0.35

    bars_hr = ax.bar(
        [i - width / 2 for i in x],
        subset["HR@10"],
        width,
        label="HR@10",
        color=palette[0],
    )
    bars_ndcg = ax.bar(
        [i + width / 2 for i in x],
        subset["NDCG@10"],
        width,
        label="NDCG@10",
        color=palette[1],
    )

    annotate_bars(ax, bars_hr)
    annotate_bars(ax, bars_ndcg)

    ax.set_title(f"{dataset} Test Metrics")
    ax.set_xticks(list(x))
    ax.set_xticklabels(subset["Model"], rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_dir / f"{dataset}_results.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def analyze() -> int:
    if not LOG_ROOT.exists():
        print(f"Log directory not found: {LOG_ROOT}")
        return 1

    records = collect_latest_records(LOG_ROOT)
    if not records:
        print("No valid log files found.")
        return 1

    data = [
        {
            "Dataset": r.dataset,
            "Model": r.model,
            "HR@10": r.hr10,
            "NDCG@10": r.ndcg10,
            "Path": str(r.path.relative_to(Path(__file__).parent)),
        }
        for r in records
    ]

    df = pd.DataFrame(data)
    df = df.sort_values(["Dataset", "Model"]).reset_index(drop=True)
    df = format_improvement(df)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for dataset in sorted(df["Dataset"].unique()):
        plot_dataset(df, dataset, RESULTS_DIR)

    table_md = build_markdown_table(df)
    summary_path = RESULTS_DIR / "summary_table.md"
    summary_path.write_text(table_md, encoding="utf-8")

    print("\nMarkdown Summary\n----------------")
    print(table_md)
    print(f"\nSaved: {summary_path}")
    print(f"Figures saved to: {RESULTS_DIR}")
    return 0


def main() -> int:
    return analyze()


if __name__ == "__main__":
    raise SystemExit(main())
