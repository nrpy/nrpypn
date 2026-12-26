"""
Shared symbols, vector operations, rational coefficients, and numerical substitution for NRPyPN.

As documented in the NRPyPN notebook
NRPyPN_shortcuts.ipynb, this Python script
provides useful shortcuts for inputting
post-Newtonian expressions into SymPy/NRPy+

Basic functions:
dot(a,b): 3-vector dot product
cross(a,b): 3-vector cross product
div(a,b): a shortcut for SymPy's sp.Rational(a,b), to declare rational numbers
num_eval(expr): Numerically evaluates NRPyPN expressions

Author:  Zachariah B. Etienne
         zachetie **at** gmail **dot* com
"""

from math import hypot, isfinite
from numbers import Complex, Real
from typing import Dict, List, Optional, SupportsFloat, Tuple

import nrpy.indexedexp as ixp  # NRPy+: Symbolic indexed expression (e.g., tensors, vectors, etc.) support
import sympy as sp  # SymPy: The Python computer algebra package upon which NRPy+ depends

# Step 1: Declare several global variables used
#         throughout NRPyPN
m1, m2 = sp.symbols("m1 m2", real=True)
S1U = ixp.declarerank1("S1U")
S2U = ixp.declarerank1("S2U")
pU = ixp.declarerank1("pU")
nU = ixp.declarerank1("nU")

drdt = sp.symbols("drdt", real=True)
Pt, Pr = sp.symbols("Pt Pr", real=True)
# Some references use r, others use q to represent the
#   distance between the two point masses. This is rather
#   confusing since q is also used to represent the
#   mass ratio m2/m1. However, q is the canonical position
#   variable name in Hamiltonian mechanics, so both are
#   well justified. It should be obvious which is which
#   throughout NRPyPN.
r, q = sp.symbols("r q", real=True)
chi1U = ixp.declarerank1("chi1U")
chi2U = ixp.declarerank1("chi2U")

# Euler-Mascheroni gamma constant:
gamma_EulerMascheroni = sp.EulerGamma

# Derived quantities used in Damour et al papers:
n12U = ixp.zerorank1()
n21U = ixp.zerorank1()
p1U = ixp.zerorank1()
p2U = ixp.zerorank1()
for _ in range(3):
    n12U[_] = +nU[_]
    n21U[_] = -nU[_]
    p1U[_] = +pU[_]
    p2U[_] = -pU[_]


def _finite_float(value: SupportsFloat, name: str) -> float:
    """
    Convert a real input to a finite float and name the failing quantity.

    :param value: Real input value
    :param name: Quantity name used in the error message
    :return: The value as a finite float
    :raises ValueError: If the value is not real or not finite
    """
    if isinstance(value, (str, bytes, bool)) or (
        isinstance(value, Complex) and not isinstance(value, Real)
    ):
        raise ValueError(f"{name} must be real and finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be real and finite") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be real and finite")
    return result


def _normalized_masses(qmassratio: float) -> Tuple[float, float]:
    """
    Normalize the component masses to unit total mass.

    :param qmassratio: Mass ratio q = m2/m1 >= 1
    :return: m1/M and m2/M
    :raises ValueError: If the mass ratio is below one or not finite, or the symmetric mass ratio is not positive
    """
    mass_ratio = _finite_float(qmassratio, "qmassratio")
    if mass_ratio < 1.0:
        raise ValueError("qmassratio must be at least one")
    mass1 = 1.0 / (1.0 + mass_ratio)
    mass2 = mass_ratio / (1.0 + mass_ratio)
    if mass1 * mass2 <= 0.0:
        raise ValueError("symmetric mass ratio must be positive")
    return mass1, mass2


def _normalized_orbit(qmassratio: float, r_over_m: float) -> Tuple[float, float, float]:
    """
    Return both normalized masses and the positive separation.

    :param qmassratio: Mass ratio q = m2/m1 >= 1
    :param r_over_m: Separation r/M, with M = m1 + m2
    :return: m1/M, m2/M, and r/M
    :raises ValueError: If the mass ratio is below one or not finite, the separation
        is not positive and finite, or the symmetric mass ratio is not positive
    """
    mass1, mass2 = _normalized_masses(qmassratio)
    radius = _finite_float(r_over_m, "r_over_m")
    if radius <= 0.0:
        raise ValueError("r_over_m must be positive")
    return mass1, mass2, radius


def _checked_spin(
    spin: Tuple[float, float, float], name: str
) -> Tuple[float, float, float]:
    """
    Check an instantaneous dimensionless spin vector.

    :param spin: Three spin components in the orbital frame
    :param name: Argument name used in the error message
    :return: The components as finite floats
    :raises ValueError: If the spin does not have three finite components or its norm exceeds one
    """
    try:
        x_component, y_component, z_component = spin
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must have three components") from exc
    x, y, z = (
        _finite_float(component, name)
        for component in (x_component, y_component, z_component)
    )
    if hypot(hypot(x, y), z) > 1.0:
        raise ValueError(f"{name} must have norm at most one")
    return x, y, z


# Step 2.a: Define dot and cross product of vectors
def dot(vec1: List[sp.Expr], vec2: List[sp.Expr]) -> sp.Expr:
    """
    Compute the dot product of two vectors.

    :param vec1: First vector
    :param vec2: Second vector
    :return: Dot product of vec1 and vec2
    """
    vec1_dot_vec2: sp.Expr = sp.sympify(0)
    for i in range(3):
        vec1_dot_vec2 += vec1[i] * vec2[i]
    return vec1_dot_vec2


def cross(vec1: List[sp.Expr], vec2: List[sp.Expr]) -> List[sp.Expr]:
    """
    Compute the cross product of two vectors.

    :param vec1: First vector
    :param vec2: Second vector
    :return: Cross product of vec1 and vec2
    """
    vec1_cross_vec2: List[sp.Expr] = ixp.zerorank1()
    LeviCivitaSymbol = ixp.LeviCivitaSymbol_dim3_rank3()
    for i in range(3):
        for j in range(3):
            for k in range(3):
                vec1_cross_vec2[i] += LeviCivitaSymbol[i][j][k] * vec1[j] * vec2[k]
    return vec1_cross_vec2


def div(a: int, b: int) -> sp.Rational:
    """
    Create a SymPy Rational number a/b=Rational(a,b) from two integers a and b.

    :param a: Numerator
    :param b: Denominator
    :return: Rational number a/b
    """
    rational: sp.Rational = sp.Rational(a, b)
    return rational


# Step 3: num_eval(expr), a means to numerically evaluate SymPy/NRPyPN
#         expressions
def num_eval(
    expr: sp.Expr,
    qmassratio: float = 1.0,  # must be >= 1
    nr: float = 12.0,  # Orbital separation
    nchi1x: float = +0.0,
    nchi1y: float = +0.0,
    nchi1z: float = +0.0,
    nchi2x: float = +0.0,
    nchi2y: float = +0.0,
    nchi2z: float = +0.0,
    nPt: Optional[float] = None,
    ndrdt: Optional[float] = None,
) -> float:
    """
    Numerically evaluate SymPy/NRPyPN expressions.

    :param expr: Expression to evaluate
    :param qmassratio: Mass ratio, must be >= 1
    :param nr: Orbital separation
    :param nchi1x: x-component of the first spin
    :param nchi1y: y-component of the first spin
    :param nchi1z: z-component of the first spin
    :param nchi2x: x-component of the second spin
    :param nchi2y: y-component of the second spin
    :param nchi2z: z-component of the second spin
    :param nPt: Optional Pt value
    :param ndrdt: Optional drdt value
    :return: Numerical value of the expression as a finite Python float
    :raises ValueError: If inputs are invalid, symbols or substitutions remain
        unresolved, or the evaluated result is non-real or non-finite

    >>> num_eval(m1, nr=0.0)
    0.5
    >>> num_eval(Pt / drdt, nPt=0.0, ndrdt=0.0)
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> num_eval(drdt / (m2 - m1), ndrdt=0.0)
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> num_eval(drdt / (m2 - m1), ndrdt=0.0, qmassratio=2.0)
    0.0
    >>> num_eval(sp.Integral(Pt, (Pt, 0, 1)), nPt=0.0)
    0.5
    >>> num_eval(Pt + sp.Integral(Pt, (Pt, 0, 1)), nPt=2.0)
    2.5
    >>> num_eval(sp.Derivative(r**2, r))
    24.0
    >>> num_eval(sp.Derivative(r * sp.Derivative(r**2, r), r))
    48.0
    >>> from math import isclose
    >>> from nrpypn.PN_p_t import PN_p_t
    >>> p_t = PN_p_t(m1, m2, chi1U, chi2U, r).p_t
    >>> nested = sp.Derivative(r * sp.Derivative(p_t, r), r)
    >>> product_rule = sp.diff(p_t, r) + r * sp.diff(p_t, r, 2)
    >>> isclose(num_eval(nested), num_eval(product_rule), rel_tol=1e-13)
    True
    >>> num_eval(sp.Derivative(m1, r))
    0.0
    >>> x, f = sp.Symbol("x"), sp.Function("f")
    >>> num_eval(sp.Subs(sp.Derivative(x**2, x), x, r))
    24.0
    >>> num_eval(sp.Derivative(f(r), r))
    Traceback (most recent call last):
        ...
    ValueError: SymPy could not evaluate the substitution
    >>> num_eval(sp.Subs(sp.Derivative(f(x), x), x, r))
    Traceback (most recent call last):
        ...
    ValueError: SymPy could not evaluate the substitution
    >>> num_eval(sp.Subs(sp.Derivative(f(x) + 1, x), x, r))
    Traceback (most recent call last):
        ...
    ValueError: SymPy could not evaluate the substitution
    >>> num_eval(Pt + 2 * drdt + r, nr=10.0, nPt=0.0, ndrdt=0.0)
    10.0
    >>> num_eval(sp.sqrt(2) + sp.pi - sp.pi) == float(sp.N(sp.sqrt(2), 32))
    True
    >>> num_eval(chi1U[0] / chi2U[0])
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> num_eval(chi1U[0] / chi2U[0], nPt=0.0)
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> num_eval(S1U[0] / chi1U[0])
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> num_eval((Pt - 1) / (drdt - 2), nPt=1.0, ndrdt=2.0)
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> num_eval(sp.sin(2 * sp.pi * m1), nPt=0.0)
    0.0
    >>> num_eval(sp.pi + gamma_EulerMascheroni) == float(sp.N(sp.pi + sp.EulerGamma, 32))
    True
    >>> num_eval(sp.Eq(m1, m2))
    Traceback (most recent call last):
        ...
    ValueError: Expression must evaluate to a real scalar
    >>> num_eval(r, nr=True)
    Traceback (most recent call last):
        ...
    ValueError: Expression must evaluate to a real scalar
    >>> num_eval(Pt, nPt=None)
    Traceback (most recent call last):
        ...
    ValueError: Expression still contains unresolved symbols: Pt
    >>> num_eval(r, nchi1x=0.8, nchi1y=0.8)
    Traceback (most recent call last):
        ...
    ValueError: chi1 must have norm at most one
    >>> _checked_spin((0.0, 0.0), "chi1")
    Traceback (most recent call last):
        ...
    ValueError: chi1 must have three components
    >>> num_eval(sp.I)
    Traceback (most recent call last):
        ...
    ValueError: Expression did not evaluate to a real float: 1.0*I
    >>> num_eval(sp.Float("1e400"))
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: inf
    """
    # Ramos-Buades et al. (arXiv:1810.00036v2, end of Sec. I) use
    # M = m_1 + m_2 = 1. Writing Q = m_2/m_1 = qmassratio gives
    #   m_1 = 1/(1+Q),   m_2 = Q/(1+Q).
    nm1, nm2 = _normalized_masses(qmassratio)
    spin1 = _checked_spin((nchi1x, nchi1y, nchi1z), "chi1")
    spin2 = _checked_spin((nchi2x, nchi2y, nchi2z), "chi2")

    # The Hamiltonians use both r and q for the separation r/M.
    substitutions = {m1: nm1, m2: nm2, r: nr, q: nr}

    # In components, Eq. (A.8) of Ajith et al. (arXiv:0709.0093v3) gives
    #   S_A^i = m_A^2 \chi_A^i.
    # The Hamiltonians use S_A^i and the circular series use \chi_A^i.
    for i, component in enumerate(spin1):
        substitutions[chi1U[i]] = component
        substitutions[S1U[i]] = component * nm1**2
    for i, component in enumerate(spin2):
        substitutions[chi2U[i]] = component
        substitutions[S2U[i]] = component * nm2**2
    if nPt is not None:
        substitutions[Pt] = _finite_float(nPt, "nPt")
    if ndrdt is not None:
        substitutions[drdt] = _finite_float(ndrdt, "ndrdt")

    # Substitute simultaneously. For example, setting \chi_1^x = 0 first
    # would reduce \chi_1^x / \chi_2^x to zero even when \chi_2^x = 0.
    expression = sp.sympify(expr)

    # Inspect each distinct subexpression once. In p_r the same frequency
    # series appears in many different powers of x = (M\Omega)^{2/3}.
    bound = set()
    derivatives = set()
    seen = set()
    terms = sp.preorder_traversal(expression)
    for term in terms:
        if term in seen:
            terms.skip()
            continue
        seen.add(term)
        if isinstance(term, sp.Derivative):
            derivatives.add(term)
        elif isinstance(term, sp.Integral):
            bound.update(term.variables)
        elif hasattr(term, "bound_symbols"):
            bound.update(term.bound_symbols)

    # For d(r dp_t/dr)/dr, evaluate dp_t/dr before differentiating the
    # product. Leave derivatives with missing inputs unresolved.
    if derivatives:
        resolved: Dict[sp.Expr, sp.Expr] = {}
        nested = []
        for d in derivatives:
            if d.free_symbols <= substitutions.keys() and all(
                v in substitutions for v in d.variables
            ):
                if len(derivatives) > 1 and d.expr.has(sp.Derivative):
                    nested.append(d)
                else:
                    resolved[d] = d.doit(deep=False)
        # Each outer derivative contains more distinct derivatives than
        # any of its inner ones. Only nested derivatives need this ordering.
        for d in sorted(nested, key=lambda d: len(d.atoms(sp.Derivative))):
            resolved[d] = d.xreplace(resolved).doit(deep=False)
        expression = expression.xreplace(resolved)
    if bound:
        # In \int_0^1 P_t dP_t, P_t is a dummy variable even if nPt was supplied.
        free = expression.free_symbols
        substitutions = {s: value for s, value in substitutions.items() if s in free}
    if bound.intersection(substitutions) or (
        derivatives and expression.has(sp.Derivative)
    ):
        # Only subs distinguishes the free and bound occurrences of P_t
        # in an expression such as P_t + \int_0^1 P_t dP_t.
        substituted = expression.subs(substitutions, simultaneous=True)
    else:
        # All remaining replacements can be made in a single pass.
        substituted = expression.xreplace(
            {symbol: sp.sympify(value) for symbol, value in substitutions.items()}
        )
    if not isinstance(substituted, sp.Expr):
        raise ValueError("Expression must evaluate to a real scalar")
    if substituted.free_symbols:
        unresolved = ", ".join(
            sorted(str(symbol) for symbol in substituted.free_symbols)
        )
        raise ValueError(f"Expression still contains unresolved symbols: {unresolved}")
    # Differentiating f(x) + 1 removes the constant, but evaluating f'(x)
    # at x = nr still leaves a Subs if f is undefined. Passing that Subs
    # to evalf() would recursively request the same substitution.
    if isinstance(substituted, sp.Subs):
        substituted = substituted.doit()
        if isinstance(substituted, sp.Subs):
            raise ValueError("SymPy could not evaluate the substitution")
    # Keep \pi and Euler's constant symbolic through substitution so that,
    # for example, sin(2 \pi m_1) vanishes exactly at m_1 = 1/2.
    evaluated = sp.N(substituted, 32)
    try:
        result = float(evaluated)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Expression did not evaluate to a real float: {evaluated}"
        ) from exc
    if not isfinite(result):
        raise ValueError(f"Expression evaluated to a non-finite value: {result}")
    return result


if __name__ == "__main__":
    import doctest
    import sys

    results = doctest.testmod()
    if results.failed > 0:
        print(f"Doctest failed: {results.failed} of {results.attempted} test(s)")
        sys.exit(1)
    else:
        print(f"Doctest passed: All {results.attempted} test(s) passed")
