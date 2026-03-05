"""Script de backtesting complet — orchestre le backtesting classique et sprint.

Usage :
    python scripts/run_backtest.py --year 2024
    python scripts/run_backtest.py --year 2023 --mode classic --target podium
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.backtest.classic_bt import ClassicBacktester
from src.backtest.sprint_bt import SprintBacktester

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def print_report_table(classic_results: dict, sprint_results: dict) -> None:
    """Affiche le tableau récapitulatif formaté."""
    print()
    print("  ┌─────────────────────────────────────────────────┐")
    print("  │  F1 Race Predictor — Rapport Backtesting        │")
    print("  ├──────────────┬────────────┬──────────┬──────────┤")
    print("  │ Cible        │ Brier Sc.  │ ROC-AUC  │ Spearman │")
    print("  ├──────────────┼────────────┼──────────┼──────────┤")

    for key, data in classic_results.items():
        target, signal = key.split("_")
        brier = f"{data.get('brier', 0):.3f}" if data.get("brier") is not None else "—"
        auc = f"{data.get('roc_auc', 0):.2f}" if data.get("roc_auc") is not None else "—"
        spearman = "—"
        print(f"  │ {target:<7} {signal:<4} │ {brier:<10} │ {auc:<8} │ {spearman:<8} │")

    if sprint_results:
        print("  ├──────────────┼────────────┼──────────┼──────────┤")
        for key, data in sprint_results.items():
            brier = f"{data.get('brier', 0):.3f}" if data.get("brier") is not None else "—"
            auc = f"{data.get('roc_auc', 0):.2f}" if data.get("roc_auc") is not None else "—"
            print(f"  │ Sprint {key:<5} │ {brier:<10} │ {auc:<8} │ {'—':<8} │")

    print("  └──────────────┴────────────┴──────────┴──────────┘")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtesting F1 Race Predictor")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--mode", type=str, default="all", choices=["classic", "sprint", "all"])
    parser.add_argument("--target", type=str, default="podium")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  F1 Race Predictor — Backtesting {args.year}")
    print(f"  Mode: {args.mode} | Cible: {args.target}")
    print(f"{'='*60}")

    classic_results = {}
    sprint_results = {}

    # Backtesting classique
    if args.mode in ("classic", "all"):
        bt = ClassicBacktester(args.target)

        for target in ["winner", "podium", "top10"]:
            bt_target = ClassicBacktester(target)
            for signal in ["T1", "T2"]:
                results = bt_target.run_walkforward(args.year, signal)
                if not results.empty:
                    classic_results[f"{target}_{signal}"] = {
                        "brier": results["brier_score"].mean(),
                        "roc_auc": results["roc_auc"].mean(),
                    }
                else:
                    classic_results[f"{target}_{signal}"] = {"brier": None, "roc_auc": None}

        # Comparaison T1 vs T2
        comparison = bt.compare_t1_vs_t2(args.year)
        if not comparison.empty:
            avg_delta = comparison["delta_roc_auc"].mean()
            print(f"\n  Apport qualifications : +{avg_delta:.4f} ROC-AUC en moyenne (T2 vs T1)")

        # Générer rapport complet
        bt.generate_report(args.year)

    # Backtesting sprint
    if args.mode in ("sprint", "all"):
        sprint_bt = SprintBacktester(args.target)
        sprint_df = sprint_bt.run_sprint_walkforward([args.year])

        if not sprint_df.empty:
            sprint_results[args.target] = {
                "brier": sprint_df["brier_score"].mean(),
                "roc_auc": sprint_df["roc_auc"].mean(),
            }

        sprint_bt.generate_sprint_report()

    # Tableau récapitulatif
    print_report_table(classic_results, sprint_results)
    print()


if __name__ == "__main__":
    main()
