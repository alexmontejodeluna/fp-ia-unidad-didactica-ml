"""Interfaz de línea de comandos para ejecutar benchmarks y corregir prácticas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .charts import render_overview_chart
from .dataset import generate_synthetic_sme_dataset
from .grader import check_target_directory
from .labs import run_all_benchmarks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fp-ud-ml",
        description="CLI de la Unidad Didáctica de ML (Módulo 5072, FP IA y Big Data).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("run-benchmark", help="Genera datos sintéticos, métricas y gráfico.")
    p_bench.add_argument("--root", default=".", help="Directorio raíz del repositorio.")
    p_bench.add_argument("--seed", type=int, default=2026, help="Semilla aleatoria reproducible.")

    p_check = sub.add_parser("check", help="Verifica prácticas o soluciones contra los contratos de evaluación.")
    p_check.add_argument("--target", required=True, help="Carpeta a verificar (ej. soluciones o practicas).")
    p_check.add_argument("--rubric", default="rubrics/rubrica_ud_5072.json", help="Ruta a la rúbrica JSON.")

    args = parser.parse_args(argv)

    if args.command == "run-benchmark":
        root = Path(args.root)
        generate_synthetic_sme_dataset(
            seed=args.seed,
            output_csv=root / "data" / "pyme_riesgo_sintetico.csv",
        )
        metrics = run_all_benchmarks(seed=args.seed)
        results_path = root / "results" / "metrics.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        chart_path = render_overview_chart(metrics, root / "assets" / "ud_ml_leakage_overview.png")
        print(f"Dataset, métricas ({results_path}) y gráfico ({chart_path}) generados correctamente.")
        return 0

    if args.command == "check":
        report = check_target_directory(args.target, rubric_path=args.rubric)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["all_passed"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
