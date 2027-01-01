"""Universal Equation Analyzer & Method/Architecture Recommender.

Inspects arbitrary LaTeX or SymPy equations and recommends:
1. Compatible numerical reference solvers (ODE & PDE)
2. Optimal PINN / Neural Operator architectures
3. Best activation functions
4. Auto-inferred physical constraints (domain, IC, BC, invariants)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List


def analyze_and_recommend(equation: str, dimension: str = "auto") -> Dict[str, Any]:
    """Analyze an arbitrary equation string and return ranked solver, PINN, and activation recommendations."""
    eq_lower = (equation or "").lower()

    # Detect dimensionality based on actual spatial partial derivatives (not ODE state variable x)
    has_x = bool(re.search(r"\\partial\s*x|partial\s+x|\\partial\s*\^?\{?\d*\}?\s*x|\bu_\{?x", eq_lower)) or "\\nabla" in eq_lower
    has_y = bool(re.search(r"\\partial\s*y|partial\s+y|\\partial\s*\^?\{?\d*\}?\s*y|\bu_\{?y", eq_lower))
    has_z = bool(re.search(r"\\partial\s*z|partial\s+z|\\partial\s*\^?\{?\d*\}?\s*z|\bu_\{?z", eq_lower))
    has_t = bool(re.search(r"\b(t|\\partial\s*t)\b", eq_lower)) or "partial t" in eq_lower or "dot" in eq_lower

    if dimension != "auto":
        dim_label = dimension
    elif has_z and has_y and has_x:
        dim_label = "3D PDE"
    elif has_y and has_x:
        dim_label = "2D PDE"
    elif has_x and has_t:
        dim_label = "1D PDE"
    else:
        dim_label = "ODE"

    # Detect mathematical regime
    is_complex = "i " in eq_lower or "i\\frac" in eq_lower or "\\psi" in eq_lower or "|\\psi|" in eq_lower
    has_3rd_deriv = "partial^3" in eq_lower or "partial^{3}" in eq_lower or "u_{xxx}" in eq_lower
    has_2nd_deriv = "partial^2" in eq_lower or "partial^{2}" in eq_lower or "u_{xx}" in eq_lower or "ddot" in eq_lower or "dot.double" in eq_lower
    has_advection = ("u\\frac{\\partial u}" in eq_lower or "u \\frac{\\partial u}" in eq_lower or "u u_x" in eq_lower)

    if is_complex:
        regime = "Complex Dispersive Wave PDE"
        regime_tag = "DISPERSIVE / COMPLEX"
    elif has_3rd_deriv:
        regime = "Dispersive Soliton PDE (3rd-Order)"
        regime_tag = "DISPERSIVE"
    elif dim_label == "ODE":
        regime = "Nonlinear / Oscillatory ODE"
        regime_tag = "ODE"
    elif has_advection and has_2nd_deriv:
        regime = "Hyperbolic-Parabolic Advection-Diffusion PDE"
        regime_tag = "HYPERBOLIC"
    elif has_2nd_deriv:
        regime = "Parabolic Diffusion / Reaction-Diffusion PDE"
        regime_tag = "PARABOLIC"
    else:
        regime = "Hyperbolic Transport / Conservation PDE"
        regime_tag = "HYPERBOLIC"

    # 1. Numerical Solvers
    if dim_label == "ODE":
        numerical_solvers = [
            {"id": "DOP853", "name": "Dormand-Prince (DOP853)", "recommended": True, "reason": "8th-order adaptive Runge-Kutta; ideal for smooth & oscillatory ODEs."},
            {"id": "RK45", "name": "Runge-Kutta 4(5) (RK45)", "recommended": True, "reason": "Fast 5th-order adaptive baseline for non-stiff ODEs."},
            {"id": "Radau", "name": "Implicit Radau IIA", "recommended": True, "reason": "L-stable implicit solver for stiff nonlinear ODEs."},
            {"id": "BDF", "name": "Backward Differentiation (BDF)", "recommended": False, "reason": "Implicit multi-step solver for stiff systems."},
            {"id": "RK4", "name": "Classic RK4 (Fixed Step)", "recommended": False, "reason": "Fixed-step 4th-order reference."},
            {"id": "Heun", "name": "Heun's / Improved Euler", "recommended": False, "reason": "2nd-order predictor-corrector baseline."},
        ]
    elif is_complex:
        numerical_solvers = [
            {"id": "SSFM", "name": "Split-Step Fourier Method (SSFM)", "recommended": True, "reason": "Exact linear dispersion in Fourier space + nonlinear phase step."},
            {"id": "Pseudospectral", "name": "Pseudospectral FFT + RK4", "recommended": True, "reason": "Spectral spatial accuracy for periodic wave equations."},
            {"id": "Crank-Nicolson", "name": "Crank-Nicolson MOL", "recommended": False, "reason": "Unconditionally stable implicit finite-difference baseline."},
        ]
    elif has_3rd_deriv:
        numerical_solvers = [
            {"id": "Pseudospectral", "name": "Pseudospectral FFT + RK4", "recommended": True, "reason": "Eliminates numerical dispersion for 3rd-order spatial derivatives."},
            {"id": "MOL_RK45", "name": "Method of Lines (RK45)", "recommended": True, "reason": "Adaptive time-stepping on finite-difference spatial stencils."},
            {"id": "Crank-Nicolson", "name": "Crank-Nicolson Implicit", "recommended": False, "reason": "2nd-order implicit time integration."},
        ]
    else:
        numerical_solvers = [
            {"id": "Crank-Nicolson", "name": "Crank-Nicolson MOL", "recommended": True, "reason": "Unconditionally stable 2nd-order implicit scheme for diffusion/advection."},
            {"id": "MOL_RK45", "name": "Method of Lines (Adaptive RK45)", "recommended": True, "reason": "High-order adaptive time integration with central/upwind FDM."},
            {"id": "Upwind_FDM", "name": "Upwind Finite Difference (FDM)", "recommended": True, "reason": "Prevents spurious oscillations near shocks and steep fronts."},
            {"id": "Pseudospectral", "name": "Fourier Spectral Method", "recommended": False, "reason": "Exponential convergence for smooth periodic domains."},
        ]

    # 2. PINN & Neural Operator Architectures
    if has_advection or "shock" in eq_lower:
        pinn_architectures = [
            {"id": "Fourier-PINN", "name": "Multi-Scale Fourier Feature PINN", "recommended": True, "reason": "Overcomes spectral bias near steep gradients and shocks."},
            {"id": "Causal-PINN", "name": "Causal Temporal PINN", "recommended": True, "reason": "Enforces temporal causality from t=0 to prevent trivial collapse."},
            {"id": "gPINN", "name": "Gradient-Enhanced PINN (gPINN)", "recommended": False, "reason": "Penalizes PDE residual gradients for sharper shock resolution."},
            {"id": "XPINN", "name": "Domain-Decomposed XPINN", "recommended": False, "reason": "Splits domain into subdomains for localized shock capturing."},
            {"id": "Self-Adaptive-PINN", "name": "Self-Adaptive PINN", "recommended": False, "reason": "Learnable pointwise loss weights."},
            {"id": "FNO", "name": "Fourier Neural Operator (FNO)", "recommended": False, "reason": "Resolution-invariant operator learning in frequency space."},
            {"id": "DeepONet", "name": "Physics-Informed DeepONet", "recommended": False, "reason": "Branch-trunk operator network for parametric families."},
            {"id": "Vanilla-PINN", "name": "Vanilla Deep PINN", "recommended": False, "reason": "Standard MLP baseline."},
        ]
    elif is_complex or has_3rd_deriv or dim_label == "ODE":
        pinn_architectures = [
            {"id": "Fourier-PINN", "name": "Multi-Scale Fourier Feature PINN", "recommended": True, "reason": "Captures multi-frequency oscillatory and wave modes accurately."},
            {"id": "SIREN-PINN", "name": "SIREN (Sinusoidal) PINN", "recommended": True, "reason": "Periodic sin() activations excel at wave & soliton dynamics."},
            {"id": "Causal-PINN", "name": "Causal Temporal PINN", "recommended": False, "reason": "Sequential time-marching curriculum."},
            {"id": "gPINN", "name": "Gradient-Enhanced PINN (gPINN)", "recommended": False, "reason": "Adds residual derivative regularization."},
            {"id": "FNO", "name": "Fourier Neural Operator (FNO)", "recommended": False, "reason": "Spectral convolution operator."},
            {"id": "DeepONet", "name": "Physics-Informed DeepONet", "recommended": False, "reason": "Operator learning across initial conditions."},
            {"id": "Vanilla-PINN", "name": "Vanilla Deep PINN", "recommended": False, "reason": "Standard MLP baseline."},
        ]
    else:
        pinn_architectures = [
            {"id": "Fourier-PINN", "name": "Multi-Scale Fourier Feature PINN", "recommended": True, "reason": "Balanced multi-scale representation for general PDEs."},
            {"id": "Self-Adaptive-PINN", "name": "Self-Adaptive PINN", "recommended": True, "reason": "Automatically balances IC, BC, and PDE residual weights."},
            {"id": "Causal-PINN", "name": "Causal Temporal PINN", "recommended": False, "reason": "Improves long-horizon time integration."},
            {"id": "gPINN", "name": "Gradient-Enhanced PINN (gPINN)", "recommended": False, "reason": "Higher-order residual smoothness."},
            {"id": "XPINN", "name": "Domain-Decomposed XPINN", "recommended": False, "reason": "Parallel subdomain decomposition."},
            {"id": "FNO", "name": "Fourier Neural Operator (FNO)", "recommended": False, "reason": "Fast spectral operator surrogate."},
            {"id": "DeepONet", "name": "Physics-Informed DeepONet", "recommended": False, "reason": "Parametric operator surrogate."},
            {"id": "Vanilla-PINN", "name": "Vanilla Deep PINN", "recommended": False, "reason": "Standard MLP baseline."},
        ]

    # 3. Activation Functions
    if is_complex or has_3rd_deriv or dim_label == "ODE":
        activations = [
            {"id": "sin", "name": "Sinusoidal (SIREN)", "recommended": True, "reason": "Infinitely differentiable; ideal for wave, soliton, and oscillatory dynamics."},
            {"id": "tanh", "name": "Hyperbolic Tangent (tanh)", "recommended": True, "reason": "Smooth, bounded, and reliable for high-order autograd derivatives."},
            {"id": "gelu", "name": "GELU", "recommended": False, "reason": "Smooth modern activation with non-zero gradients."},
            {"id": "swish", "name": "Swish / SiLU", "recommended": False, "reason": "Smooth self-gated activation."},
        ]
    else:
        activations = [
            {"id": "tanh", "name": "Hyperbolic Tangent (tanh)", "recommended": True, "reason": "Gold-standard smooth activation for 2nd/3rd-order PDE autograd."},
            {"id": "swish", "name": "Swish / SiLU", "recommended": True, "reason": "Smooth non-monotonic activation that avoids vanishing gradients."},
            {"id": "gelu", "name": "GELU", "recommended": False, "reason": "Smooth Gaussian-weighted activation."},
            {"id": "sin", "name": "Sinusoidal (SIREN)", "recommended": False, "reason": "Best for high-frequency or periodic solutions."},
        ]

    # 4. Auto-inferred constraints
    invariant = "l2_energy" if (is_complex or has_advection or has_3rd_deriv) else "mass"
    auto_constraints = {
        "dimension": dim_label,
        "regime": regime,
        "regime_tag": regime_tag,
        "invariant": invariant,
        "boundary_type": "periodic" if (is_complex or has_3rd_deriv) else "dirichlet",
    }

    return {
        "dimension": dim_label,
        "regime": regime,
        "regime_tag": regime_tag,
        "numerical_solvers": numerical_solvers,
        "pinn_architectures": pinn_architectures,
        "activations": activations,
        "auto_constraints": auto_constraints,
    }
