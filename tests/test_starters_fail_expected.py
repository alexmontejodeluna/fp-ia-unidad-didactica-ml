"""Verifica que las plantillas iniciales de los alumnos fallan hasta que se resuelvan."""

from __future__ import annotations

from pathlib import Path

from fp_ud_ml.grader import check_target_directory

ROOT = Path(__file__).resolve().parents[1]


def test_starter_templates_fail_before_student_fixes() -> None:
    report = check_target_directory(ROOT / "practicas")
    assert report["all_passed"] is False
    assert report["passed_count"] == 0
    for chk in report["checks"]:
        assert chk["passed"] is False
