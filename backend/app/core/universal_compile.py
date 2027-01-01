"""Universal Symbolic-to-NumPy Compiler for Custom Equations."""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple
import numpy as np
import sympy as sp


def compile_rhs_numpy(expr_str: str, var_names: Tuple[str, ...] = ("t", "y")) -> Callable:
    """Compile an arbitrary SymPy expression string into a fast vectorized NumPy callable."""
    symbols = [sp.Symbol(v) for v in var_names]
    local_dict = {v: s for v, s in zip(var_names, symbols)}
    expr = sp.sympify(expr_str, locals=local_dict)
    return sp.lambdify(symbols, expr, modules=["numpy"])


def benchmark_ode_solvers(
    rhs: Callable,
    y0: np.ndarray,
    t_span: Tuple[float, float] = (0.0, 2.0),
    n_eval: int = 100,
    solvers: Tuple[str, ...] = ("DOP853", "RK45", "Radau", "BDF"),
) -> Dict[str, Any]:
    """Run multiple real SciPy ODE solvers and return measured wall-clock time and L2 diff vs DOP853."""
    import time
    from scipy.integrate import solve_ivp

    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    results = []
    ref_y = None

    for method in solvers:
        t0 = time.perf_counter()
        try:
            sol = solve_ivp(rhs, t_span, y0, method=method, t_eval=t_eval, rtol=1e-7, atol=1e-9)
            dt = time.perf_counter() - t0
            if sol.success:
                if ref_y is None:
                    ref_y = sol.y
                l2 = float(np.linalg.norm(sol.y - ref_y) / (np.linalg.norm(ref_y) + 1e-12))
                results.append({"solver": method, "status": "ok", "wall_s": round(dt, 4), "rel_l2": l2})
            else:
                results.append({"solver": method, "status": "failed", "wall_s": round(dt, 4), "rel_l2": None})
        except Exception as exc:
            results.append({"solver": method, "status": f"error: {exc}", "wall_s": None, "rel_l2": None})

    return {"solvers": results, "reference": results[0]["solver"] if results else None}
