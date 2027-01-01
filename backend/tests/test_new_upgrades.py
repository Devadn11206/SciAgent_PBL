"""Smoke tests for the new universal recommender, multi-solver benchmark, and LaTeX/Crossref exporters."""

import numpy as np
from backend.app.core.method_recommender import analyze_and_recommend
from backend.app.core.universal_compile import benchmark_ode_solvers, compile_rhs_numpy
from backend.app.reports.crossref_refs import CORE_VERIFIED_REFS
from backend.app.reports.latex_paper_builder import build_latex_manuscript


def test_method_recommender_pde_and_ode():
    res_pde = analyze_and_recommend(r"\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}")
    assert res_pde["dimension"] == "1D PDE"
    assert len(res_pde["numerical_solvers"]) >= 3
    assert len(res_pde["pinn_architectures"]) >= 5
    assert len(res_pde["activations"]) >= 4

    res_ode = analyze_and_recommend(r"\ddot{x} + \delta \dot{x} + x^3 = \gamma \cos(\omega t)")
    assert res_ode["dimension"] == "ODE"
    assert any(s["id"] == "DOP853" for s in res_ode["numerical_solvers"])


def test_universal_compile_and_ode_benchmark():
    rhs = compile_rhs_numpy("-0.5 * y", var_names=("t", "y"))
    bench = benchmark_ode_solvers(rhs, np.array([1.0]), t_span=(0.0, 1.0), n_eval=25, solvers=("DOP853", "RK45"))
    assert len(bench["solvers"]) == 2
    assert all(s["status"] == "ok" for s in bench["solvers"])


def test_latex_manuscript_all_formats():
    run_dict = {"id": "smoke", "problem_id": "burgers", "problem_name": "Burgers"}
    for fmt in ("single_column", "ieee", "acm", "neurips", "elsevier", "springer_lncs"):
        built = build_latex_manuscript(run_dict, journal_format=fmt)
        assert "\\begin{document}" in built["main_tex"]
        assert "@article{ref1" in built["references_bib"]
    assert len(CORE_VERIFIED_REFS) >= 15
