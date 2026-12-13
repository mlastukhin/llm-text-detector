"""Plot bias-adjusted prevalence and raw alarm rates in Russian and English."""
import argparse

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    table = pd.read_csv(args.data)
    totals = table[table.domain == "ALL"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    fig.suptitle("Оценка доли LLM-текста в срезах Common Crawl", fontsize=14, fontweight="bold")
    for lang, name, axis in zip(("en", "ru"), ("Английский", "Русский"), axes):
        sub = totals[totals.lang == lang].sort_values("year")
        axis.set_title(name)
        axis.axvspan(2017.6, 2021.5, color="#eaecef", alpha=.85, zorder=0, label="До 2022 года")
        axis.fill_between(sub.year, sub.ci_low, sub.ci_high, color="#4169a7", alpha=.18,
                          label="95% интервал")
        axis.plot(sub.year, sub.raw_share, "--o", color="#a04d12", ms=3, label="Срабатывания")
        axis.plot(sub.year, sub.corrected_share, "-o", color="#254c87", ms=4, label="С поправкой")
        axis.set_xticks(range(2018, 2027, 2))
        axis.set_xlim(2017.7, 2026.3)
        axis.set_ylim(bottom=0)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(args.out, dpi=185)


if __name__ == "__main__":
    main()
