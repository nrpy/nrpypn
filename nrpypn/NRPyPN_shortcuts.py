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
from typing import List, Optional, Tuple, Union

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


def _finite_float(value: float, name: str) -> float:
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
    :raises ValueError: If inputs are invalid, unresolved symbols remain, or the evaluated result is non-real or non-finite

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
    >>> num_eval(Pt + 2 * drdt + r, nr=10.0, nPt=0.0, ndrdt=0.0)
    10.0
    >>> num_eval(sp.sqrt(2) + sp.pi - sp.pi) == float(sp.N(sp.sqrt(2), 32))
    True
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
    # DERIVED QUANTITIES BELOW
    # We want m1+m2 = 1, so that
    #         m2/m1 = qmassratio
    nm1, nm2 = _normalized_masses(qmassratio)
    nchi1x, nchi1y, nchi1z = _checked_spin((nchi1x, nchi1y, nchi1z), "chi1")
    nchi2x, nchi2y, nchi2z = _checked_spin((nchi2x, nchi2y, nchi2z), "chi2")

    nS1U0 = nchi1x * nm1**2
    nS1U1 = nchi1y * nm1**2
    nS1U2 = nchi1z * nm1**2
    nS2U0 = nchi2x * nm2**2
    nS2U1 = nchi2y * nm2**2
    nS2U2 = nchi2z * nm2**2

    substitutions: List[Tuple[sp.Expr, Union[float, sp.Expr]]] = []
    if nPt is not None:
        nPt = _finite_float(nPt, "nPt")
        substitutions.append((Pt, nPt))
    if ndrdt is not None:
        ndrdt = _finite_float(ndrdt, "ndrdt")
        substitutions.append((drdt, ndrdt))
    substitutions.extend(
        [
            (m1, nm1),
            (m2, nm2),
            (S1U[0], nS1U0),
            (S1U[1], nS1U1),
            (S1U[2], nS1U2),
            (S2U[0], nS2U0),
            (S2U[1], nS2U1),
            (S2U[2], nS2U2),
            (chi1U[0], nchi1x),
            (chi1U[1], nchi1y),
            (chi1U[2], nchi1z),
            (chi2U[0], nchi2x),
            (chi2U[1], nchi2y),
            (chi2U[2], nchi2z),
            (r, nr),
            (q, nr),
            (sp.pi, sp.N(sp.pi, 32)),
            (gamma_EulerMascheroni, sp.N(sp.EulerGamma, 32)),
        ]
    )
    # A zero numerator must not cancel a denominator that also becomes zero.
    substituted = sp.sympify(expr)
    if nPt == 0.0 or ndrdt == 0.0:
        # Replace atoms in one pass for algebraic expressions. Only subs
        # respects bound variables and unevaluated derivatives.
        if any(
            hasattr(term, "bound_symbols") or isinstance(term, sp.Derivative)
            for term in sp.preorder_traversal(substituted)
        ):
            substituted = substituted.subs(substitutions, simultaneous=True)
        else:
            substituted = substituted.xreplace(
                {symbol: sp.sympify(value) for symbol, value in substitutions}
            )
    else:
        for symbol, value in substitutions:
            substituted = substituted.subs(symbol, value)
    if substituted.free_symbols:
        unresolved = ", ".join(
            sorted(str(symbol) for symbol in substituted.free_symbols)
        )
        raise ValueError(f"Expression still contains unresolved symbols: {unresolved}")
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
