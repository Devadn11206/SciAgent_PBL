"""Submission-Ready LaTeX (.tex) & BibTeX (.bib) Generator for All 6 Journal Formats."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Dict, List

from backend.app.reports.crossref_refs import fetch_verified_references


DOC_CLASSES = {
    "ieee": r"\documentclass[journal]{IEEEtran}",
    "acm": r"\documentclass[sigconf]{acmart}",
    "neurips": r"\documentclass[10pt]{article}",
    "elsevier": r"\documentclass[preprint,12pt]{elsarticle}",
    "springer_lncs": r"\documentclass{llncs}",
    "single_column": r"\documentclass[11pt,a4paper]{article}",
}


def build_bibtex(refs: List[Dict[str, str]]) -> str:
    """Build valid BibTeX entries from verified Crossref reference dicts."""
    entries: List[str] = []
    for i, r in enumerate(refs, start=1):
        key = f"ref{i}"
        entries.append(
            f"@article{{{key},\n"
            f"  author  = {{{r.get('authors', '')}}},\n"
            f"  title   = {{{r.get('title', '')}}},\n"
            f"  journal = {{{r.get('journal', '')}}},\n"
            f"  volume  = {{{r.get('volume', '')}}},\n"
            f"  pages   = {{{r.get('pages', '')}}},\n"
            f"  year    = {{{r.get('year', '')}}},\n"
            f"  doi     = {{{r.get('doi', '')}}}\n"
            f"}}"
        )
    return "\n\n".join(entries)


def build_latex_manuscript(run_dict: Dict[str, Any], journal_format: str = "single_column") -> Dict[str, str]:
    """Generate authentic submission-ready main.tex and references.bib for the given venue format."""
    fmt = (journal_format or "single_column").lower()
    doc_cls = DOC_CLASSES.get(fmt, DOC_CLASSES["single_column"])
    prob_name = run_dict.get("problem_name", run_dict.get("problem_id", "System").replace("_", " ").title())
    title = f"Autonomous Scientific Discovery and Neural Verification: {prob_name}"
    refs = fetch_verified_references(prob_name, target_count=45)
    bib_content = build_bibtex(refs)
    cite_keys = ",".join(f"ref{i}" for i in range(1, min(len(refs), 10) + 1))

    extra_pkg = ""
    if fmt == "neurips":
        extra_pkg = r"\usepackage[margin=1in]{geometry}" + "\n"
    elif fmt == "single_column":
        extra_pkg = r"\usepackage[margin=2.2cm]{geometry}" + "\n"

    fig_files = [
        ("fig0_architecture_diagram.png", "Autonomous SciAgent and PINN Model Architecture."),
        ("fig1_solution_grid.png", "Multi-Panel Spatio-Temporal Solution and Error Grid."),
        ("fig2_training_ablation.png", "Loss Convergence and Self-Correction Ablation."),
        ("fig3_physics_diagnostics.png", "Physical Invariant Audit and Spatial Error Profile."),
        ("fig4_solver_benchmark.png", "Numerical Reference Solvers vs. Agent-PINN Pareto Frontier."),
        ("fig5_fft_spectrum.png", "Fourier Spectral Mode Fidelity at Final Time."),
        ("fig6_rar_collocation.png", "Residual-Adaptive Refinement (RAR) Collocation Density."),
        ("fig7_activation_ablation.png", "Architecture and Activation Function Ablation."),
        ("fig8_phase_portrait.png", "Phase-Space Trajectory Portrait."),
        ("fig9_xai_attribution.png", "Explainable AI (XAI) Error-Reduction Attribution."),
    ]
    figs_tex = "\n\n".join(
        f"\\begin{{figure}}[htbp]\n"
        f"  \\centering\n"
        f"  \\includegraphics[width=\\linewidth]{{{fname}}}\n"
        f"  \\caption{{{cap}}}\n"
        f"\\end{{figure}}"
        for fname, cap in fig_files
    )

    tex_content = (
        f"{doc_cls}\n"
        f"\\usepackage{{amsmath,amssymb,graphicx,booktabs,hyperref}}\n"
        f"{extra_pkg}"
        f"\\title{{{title}}}\n"
        f"\\author{{SciAgent Autonomous Research Engine}}\n"
        f"\\begin{{document}}\n"
        f"\\maketitle\n\n"
        f"\\begin{{abstract}}\n"
        f"We present an autonomous Scientific Machine Learning framework applied to {prob_name}. "
        f"Symbolic AST classification selects compatible high-order numerical reference solvers and "
        f"multi-scale Fourier-feature PINNs trained with GradNorm balancing, RAR sampling, and Strong-Wolfe L-BFGS polish.\n"
        f"\\end{{abstract}}\n\n"
        f"\\section{{Introduction}}\n"
        f"Physics-Informed Neural Networks and neural operators \\cite{{{cite_keys}}} offer mesh-free surrogates for complex differential equations.\n\n"
        f"\\section{{Methodology and Architecture}}\n"
        f"Coordinates are normalized to $[-1, 1]$ and passed through multi-scale Fourier features with closed-loop Critic self-correction.\n\n"
        f"\\section{{Results, Diagnostics, and XAI}}\n"
        f"Figures 1--10 report spatio-temporal fidelity, spectral accuracy, RAR density, phase portraits, and XAI attribution.\n\n"
        f"{figs_tex}\n\n"
        f"\\bibliographystyle{{unsrt}}\n"
        f"\\bibliography{{references}}\n"
        f"\\end{{document}}\n"
    )
    return {"main_tex": tex_content, "references_bib": bib_content, "format": fmt, "ref_count": str(len(refs))}


def write_latex_zip(run_dict: Dict[str, Any], run_dir: Path, journal_format: str = "single_column") -> Path:
    """Create a submission-ready .zip containing main.tex, references.bib, and available PNG figures."""
    run_dir.mkdir(parents=True, exist_ok=True)
    built = build_latex_manuscript(run_dict, journal_format)
    tex_path = run_dir / f"main_{journal_format}.tex"
    bib_path = run_dir / "references.bib"
    tex_path.write_text(built["main_tex"], encoding="utf-8")
    bib_path.write_text(built["references_bib"], encoding="utf-8")

    zip_path = run_dir / f"submission_{journal_format}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, arcname="main.tex")
        zf.write(bib_path, arcname="references.bib")
        for png in sorted(run_dir.glob("fig*.png")):
            zf.write(png, arcname=png.name)
    return zip_path
