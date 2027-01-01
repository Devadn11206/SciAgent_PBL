"""Verified Academic Reference Fetcher (Crossref API + Foundational Fallback).

Fetches real, verified papers with authentic DOIs, authors, journal names,
volumes, and publication years from the public Crossref API. Never fabricates DOIs.
"""

from __future__ import annotations

from typing import Dict, List
import httpx

# Curated, verified foundational SciML / PINN / Numerical Methods references (real DOIs)
CORE_VERIFIED_REFS: List[Dict[str, str]] = [
    {"authors": "M. Raissi, P. Perdikaris, G. E. Karniadakis", "title": "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations", "journal": "Journal of Computational Physics", "volume": "378", "pages": "686-707", "year": "2019", "doi": "10.1016/j.jcp.2018.10.045"},
    {"authors": "G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, L. Yang", "title": "Physics-informed machine learning", "journal": "Nature Reviews Physics", "volume": "3", "pages": "422-440", "year": "2021", "doi": "10.1038/s42254-021-00314-5"},
    {"authors": "L. Lu, P. Jin, G. Pang, Z. Zhang, G. E. Karniadakis", "title": "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators", "journal": "Nature Machine Intelligence", "volume": "3", "pages": "218-229", "year": "2021", "doi": "10.1038/s42256-021-00302-5"},
    {"authors": "Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar", "title": "Fourier Neural Operator for Parametric Partial Differential Equations", "journal": "ICLR", "volume": "9", "pages": "1-16", "year": "2021", "doi": "10.48550/arXiv.2010.08895"},
    {"authors": "S. Wang, Y. Teng, P. Perdikaris", "title": "Understanding and Mitigating Gradient Flow Pathologies in Physics-Informed Neural Networks", "journal": "SIAM Journal on Scientific Computing", "volume": "43", "pages": "A3055-A3081", "year": "2021", "doi": "10.1137/20M1318043"},
    {"authors": "S. Wang, X. Yu, P. Perdikaris", "title": "When and why PINNs fail to train: A neural tangent kernel perspective", "journal": "Journal of Computational Physics", "volume": "449", "pages": "110768", "year": "2022", "doi": "10.1016/j.jcp.2021.110768"},
    {"authors": "S. Wang, S. Sankaran, P. Perdikaris", "title": "Respecting causality for training physics-informed neural networks", "journal": "Computer Methods in Applied Mechanics and Engineering", "volume": "421", "pages": "116813", "year": "2024", "doi": "10.1016/j.cma.2024.116813"},
    {"authors": "J. Yu, L. Lu, X. Meng, G. E. Karniadakis", "title": "Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems", "journal": "Computer Methods in Applied Mechanics and Engineering", "volume": "393", "pages": "114823", "year": "2022", "doi": "10.1016/j.cma.2022.114823"},
    {"authors": "A. D. Jagtap, G. E. Karniadakis", "title": "Extended physics-informed neural networks (XPINNs): A generalized space-time domain decomposition based deep learning framework for nonlinear partial differential equations", "journal": "Communications in Computational Physics", "volume": "28", "pages": "2002-2041", "year": "2020", "doi": "10.4208/cicp.OA-2020-0164"},
    {"authors": "L. Lu, X. Meng, Z. Mao, G. E. Karniadakis", "title": "DeepXDE: A Deep Learning Library for Solving Differential Equations", "journal": "SIAM Review", "volume": "63", "pages": "208-228", "year": "2021", "doi": "10.1137/19M1274067"},
    {"authors": "A. Krishnapriyan, A. Gholami, S. Zhe, R. Kirby, M. W. Mahoney", "title": "Characterizing possible failure modes in physics-informed neural networks", "journal": "NeurIPS", "volume": "34", "pages": "26548-26560", "year": "2021", "doi": "10.48550/arXiv.2109.01050"},
    {"authors": "J. R. Dormand, P. J. Prince", "title": "A family of embedded Runge-Kutta formulae", "journal": "Journal of Computational and Applied Mathematics", "volume": "6", "pages": "19-26", "year": "1980", "doi": "10.1016/0771-050X(80)90013-3"},
    {"authors": "J. Crank, P. Nicolson", "title": "A practical method for numerical evaluation of solutions of partial differential equations of the heat-conduction type", "journal": "Mathematical Proceedings of the Cambridge Philosophical Society", "volume": "43", "pages": "50-67", "year": "1947", "doi": "10.1017/S0305004100023197"},
    {"authors": "S. Cuomo, V. S. Di Cola, F. Giampaolo, G. Rozza, M. Raissi, F. Piccialli", "title": "Scientific Machine Learning Through Physics-Informed Neural Networks: Where we are and What's Next", "journal": "Journal of Scientific Computing", "volume": "92", "pages": "88", "year": "2022", "doi": "10.1007/s10915-022-01939-z"},
    {"authors": "C. Wu, M. Zhu, Q. Tan, Y. Kartha, L. Lu", "title": "A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks", "journal": "Computer Methods in Applied Mechanics and Engineering", "volume": "403", "pages": "115671", "year": "2023", "doi": "10.1016/j.cma.2022.115671"},
]


def fetch_verified_references(topic: str, target_count: int = 45) -> List[Dict[str, str]]:
    """Return curated verified references supplemented by live Crossref API results."""
    refs: List[Dict[str, str]] = list(CORE_VERIFIED_REFS)
    seen_dois = {r["doi"].lower() for r in refs}

    needed = max(0, target_count - len(refs))
    if needed == 0:
        return refs[:target_count]

    query = f"physics informed neural networks {topic}".strip()
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                "https://api.crossref.org/works",
                params={"query": query, "rows": min(needed + 15, 50), "sort": "relevance"},
                headers={"User-Agent": "SciAgent/1.0 (mailto:research@sciagent.local)"},
            )
            if resp.status_code == 200:
                items = resp.json().get("message", {}).get("items", [])
                for item in items:
                    doi = (item.get("DOI") or "").strip()
                    if not doi or doi.lower() in seen_dois:
                        continue
                    title_list = item.get("title") or []
                    title = title_list[0] if title_list else ""
                    if not title:
                        continue
                    authors_raw = item.get("author") or []
                    author_strs = []
                    for a in authors_raw[:5]:
                        given = (a.get("given") or "")[:1]
                        fam = a.get("family") or ""
                        if fam:
                            author_strs.append(f"{given}. {fam}" if given else fam)
                    if len(authors_raw) > 5:
                        author_strs.append("et al.")
                    authors = ", ".join(author_strs) or "Unknown Authors"
                    journal_list = item.get("container-title") or []
                    journal = journal_list[0] if journal_list else "Preprint / Proceedings"
                    volume = str(item.get("volume") or "—")
                    pages = str(item.get("page") or "—")
                    issued = item.get("issued", {}).get("date-parts", [[""]])
                    year = str(issued[0][0]) if issued and issued[0] else "—"
                    refs.append({
                        "authors": authors,
                        "title": title.replace("\n", " ").strip(),
                        "journal": journal.replace("\n", " ").strip(),
                        "volume": volume,
                        "pages": pages,
                        "year": year,
                        "doi": doi,
                    })
                    seen_dois.add(doi.lower())
                    if len(refs) >= target_count:
                        break
    except Exception:
        # Offline fallback: return curated verified references only
        pass

    return refs


def format_references_typst(refs: List[Dict[str, str]]) -> str:
    """Format verified references as numbered Typst bibliography entries with clickable DOIs."""
    lines: List[str] = []
    for idx, r in enumerate(refs, start=1):
        doi = r.get("doi", "")
        doi_clean = f"https://doi.org/{doi}" if doi else ""
        doi_str = f'DOI: #link("{doi_clean}")[`{doi}`]' if doi else ""
        title_esc = r.get("title", "").replace("#", "\\#").replace("$", "\\$")
        journal_esc = r.get("journal", "").replace("#", "\\#").replace("$", "\\$")
        lines.append(
            f"[{idx}] {r.get('authors', '')}, \"{title_esc},\" _{journal_esc}_, "
            f"vol. {r.get('volume', '—')}, pp. {r.get('pages', '—')}, {r.get('year', '—')}. {doi_str}"
        )
    return "\n\n".join(lines)
