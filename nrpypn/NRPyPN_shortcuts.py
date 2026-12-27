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
from typing import Dict, List, Optional, Set, SupportsFloat, Tuple, Union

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
    >>> def undefined(expr, **inputs):
    ...     try:
    ...         num_eval(expr, **inputs)
    ...     except ValueError as error:
    ...         return str(error) in (
    ...             "Expression evaluated to a non-finite value: nan",
    ...             "Expression did not evaluate to a real float: zoo",
    ...         )
    ...     return False
    >>> residual = (drdt - 4 * Pr) / (4 * Pr)
    >>> undefined(sp.Subs(residual, Pr, 0), ndrdt=0.0)
    True
    >>> num_eval(sp.Subs(drdt / Pr, Pr, 0), ndrdt=0.0)
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> num_eval(sp.Subs(Pr / drdt, Pr, 0), ndrdt=0.0)
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> v = sp.Derivative(2 * Pr**2, Pr).subs(Pr, 0)
    >>> undefined((drdt - v) / v, ndrdt=0.0)
    True
    >>> relative = sp.Subs(residual, Pr, drdt/4)
    >>> undefined(relative + sp.Subs(drdt, drdt, 0), ndrdt=0.0)
    True
    >>> mixed = sp.Subs(4*Pr/drdt, Pr, drdt/4) + sp.Derivative(drdt**2, drdt)
    >>> num_eval(mixed, ndrdt=0.0)
    Traceback (most recent call last):
        ...
    ValueError: Expression evaluated to a non-finite value: nan
    >>> num_eval(mixed, ndrdt=0.001)
    1.002
    >>> num_eval(sp.Subs(residual, (drdt, Pr), (0, drdt/4)), ndrdt=0.001)
    -1.0
    >>> num_eval(sp.Subs(Pt + Pr, (Pt, Pr), (0, Pt)), nPt=2.0)
    2.0
    >>> H = 2*Pt**2 - 1/(4*r)
    >>> circular = 1/(4*sp.sqrt(r))
    >>> orbit = sp.Subs(sp.Subs(H, Pt, circular), r, 16)
    >>> num_eval(orbit, nr=12.0) == num_eval(orbit, nr=20.0) == -1/128
    True
    >>> num_eval(sp.Subs(sp.Subs(sp.Derivative(H, Pt), Pt, circular), r, 16))
    0.25
    >>> undefined(sp.Subs(sp.Subs(1/Pr, Pr, drdt/4), drdt, 0), ndrdt=0.001)
    True
    >>> point = sp.Derivative(drdt**2/8, drdt)
    >>> num_eval(sp.Subs(4*Pr/drdt, Pr, point), ndrdt=0.001)
    1.0
    >>> undefined(sp.Subs(residual, Pr, point), ndrdt=0.0)
    True
    >>> num_eval(sp.Subs(Pr, Pr, Pt + sp.Integral(Pt, (Pt, 0, 1))), nPt=2.0)
    2.5
    >>> num_eval(sp.Subs(residual, Pr, sp.Rational(1, 4000)), ndrdt=0.001)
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
    >>> L = sp.Symbol("L", real=True)
    >>> work = sp.Integral(-4*L**2/r**3 + 1/(4*r**2), (r, 10, 12))
    >>> slope = sp.Derivative(sp.Subs(work, L, r*Pt), r)
    >>> isclose(num_eval(slope, nPt=0.085), -11*0.085**2*12/900, rel_tol=1e-13)
    True
    >>> num_eval(sp.Derivative(sp.Subs(sp.Sum(L*r, (r, 1, 3)), L, r), r))
    6.0
    >>> spin_orbit = S1U[2]*(2*Pt + 3*Pt*m2/(2*m1))/r**2
    >>> velocity = sp.Derivative(spin_orbit, Pt)
    >>> ref = S1U[2]*(2 + 3*m2/(2*m1))/r**2
    >>> alt = ref.xreplace({S1U[2]: m1**2*chi1U[2]})
    >>> ratios = [velocity/vref for vref in (ref, alt)]
    >>> errors = [(velocity-vref)/vref for vref in (ref, alt)]
    >>> def comparisons(expressions):
    ...     for expr in expressions:
    ...         yield expr
    ...         yield sp.Integral(expr, (r, 10, 12))/2
    ...         yield sp.Sum(expr/3, (r, 10, 12))
    >>> all(undefined(expr, nPt=0.085) for expr in comparisons(ratios + errors))
    True
    >>> all(isclose(num_eval(expr, nPt=0.085, nchi1z=0.5), 1.0, rel_tol=1e-13)
    ...     for expr in comparisons(ratios))
    True
    >>> all(num_eval(expr, nPt=0.085, nchi1z=0.5) == 0.0
    ...     for expr in comparisons(errors))
    True
    >>> from nrpypn.PN_p_t import PN_p_t
    >>> p_t = PN_p_t(m1, m2, chi1U, chi2U, r).p_t
    >>> nested = sp.Derivative(r * sp.Derivative(p_t, r), r)
    >>> product_rule = sp.diff(p_t, r) + r * sp.diff(p_t, r, 2)
    >>> isclose(num_eval(nested), num_eval(product_rule), rel_tol=1e-13)
    True
    >>> u = sp.Symbol("u", positive=True)
    >>> series = PN_p_t(m1, m2, chi1U, chi2U, q).p_t
    >>> doubled = sp.Subs(sp.Subs(series, q, r), r, 2*r)
    >>> inverse = sp.Subs(sp.Subs(series, q, 1/u), u, 1/r)
    >>> isclose(num_eval(doubled), num_eval(series, nr=24.0), rel_tol=1e-13)
    True
    >>> isclose(num_eval(inverse), num_eval(series), rel_tol=1e-13)
    True
    >>> p = PN_p_t(m1, m2, chi1U, chi2U, 1/u).p_t
    >>> dp_du = sp.Derivative(p, u).subs(u, 1/r)
    >>> transformed = sp.Derivative(-dp_du/r, r)
    >>> isclose(num_eval(transformed), num_eval(product_rule), rel_tol=1e-13)
    True
    >>> d = sp.Derivative(q**2, q).subs(q, 2*r)
    >>> num_eval(sp.Derivative(r*d, r), nr=6.0)
    48.0
    >>> num_eval(sp.Derivative(m1, r))
    0.0
    >>> x, f = sp.Symbol("x"), sp.Function("f")
    >>> num_eval(sp.Subs(sp.Derivative(x**2, x), x, r))
    24.0
    >>> num_eval(sp.Subs(sp.Derivative(x + Pt, x), x, r))
    Traceback (most recent call last):
        ...
    ValueError: Expression still contains unresolved symbols: Pt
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
    substitutions: Dict[sp.Expr, Union[float, sp.Expr]] = {
        m1: nm1,
        m2: nm2,
        r: nr,
        q: nr,
    }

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
    expression: sp.Basic = sp.sympify(expr)

    # Inspect each distinct subexpression once. In p_r the same frequency
    # series appears in many different powers of x = (M\Omega)^{2/3}.
    bound = set()
    delayed = False
    multiple = False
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
        elif isinstance(term, sp.Subs):
            delayed = True
            if len(term.variables) > 1:
                multiple = True
        elif isinstance(term, (sp.Integral, sp.Sum)):
            bound.update(term.variables)
        elif hasattr(term, "bound_symbols"):
            bound.update(term.bound_symbols)

    if multiple:
        # SymPy flattens Subs(Subs(H, Pt, p(r)), r, R). The later binding
        # sets the radius in p(r) too, before we look for missing inputs.
        def compose(body: sp.Expr, variables: sp.Tuple, points: sp.Tuple) -> sp.Subs:
            later: Dict[sp.Expr, sp.Expr] = {}
            for variable, point in reversed(list(zip(variables, points))):
                linked = [v for v in later if v in point.free_symbols]
                if linked:
                    point = sp.Subs(point, linked, [later[v] for v in linked])
                later[variable] = point
            return sp.Subs(body, variables, [later[v] for v in variables])

        expression = expression.replace(sp.Subs, compose)

    # For d(r dp_t/dr)/dr, evaluate dp_t/dr before differentiating the
    # product. Leave derivatives with missing inputs unresolved.
    def resolve(node: sp.Basic, terms: Set[sp.Derivative]) -> sp.Basic:
        resolved: Dict[sp.Expr, sp.Expr] = {}
        nested = []
        for d in terms:
            if d.free_symbols <= substitutions.keys() and all(
                v in substitutions for v in d.variables
            ):
                if len(terms) > 1 and d.expr.has(sp.Derivative):
                    nested.append(d)
                else:
                    resolved[d] = d.doit(deep=False)
        # Each outer derivative contains more distinct derivatives than
        # any of its inner ones. Only nested derivatives need this ordering.
        for d in sorted(nested, key=lambda d: len(d.atoms(sp.Derivative))):
            resolved[d] = d.xreplace(resolved).doit(deep=False)
        # Substitute the derivative and its reference value together.
        # Simplifying (dH/dPt)/ref symbolically can turn 0/0 into 1.
        if (
            not isinstance(node, sp.Derivative)
            and len(resolved) == len(terms)
            and not any(value.has(sp.Derivative) for value in resolved.values())
            and not (delayed and node.has(sp.Subs))
        ):
            # Keep integration and summation variables symbolic. If a
            # variable is also free elsewhere, leave numerical substitution
            # to subs below, which distinguishes the two scopes.
            inputs = {
                s: sp.sympify(v)
                for s, v in substitutions.items()
                if s not in bound and (delayed or s in seen)
            }
            if bound and (
                node.has_free(*bound)
                if hasattr(node, "has_free")
                else bound.intersection(node.free_symbols)
            ):
                aliases = {s: sp.Dummy() for s in inputs}
                substitutions.update(
                    {alias: substitutions[s] for s, alias in aliases.items()}
                )
                return node.xreplace(
                    {d: value.xreplace(aliases) for d, value in resolved.items()}
                )
            inputs.update({d: value.xreplace(inputs) for d, value in resolved.items()})
            return node.xreplace(inputs)
        return node.xreplace(resolved)

    # Differentiation can remove a missing input, e.g. d(x + P_t)/dx.
    # Leave the substitution unresolved until all free inputs are known.
    if delayed and expression.free_symbols <= substitutions.keys():

        def differentiate(node: sp.Basic) -> sp.Basic:
            return node.replace(
                lambda term: isinstance(term, sp.Derivative),
                lambda d: d.doit(deep=False),
            )

        # Keep a point symbolic only in the variables of enclosing operations.
        # For example, d/dr needs the r in u = 1/r, but a derivative in a
        # separate summand has no effect on the evaluation point.
        def at_point(node: sp.Basic, local: Set[sp.Basic]) -> sp.Basic:
            if not isinstance(node, sp.Subs):
                if isinstance(node, (sp.Derivative, sp.Integral, sp.Sum)):
                    local = local.union(node.variables)
                elif hasattr(node, "bound_symbols"):
                    local = local.union(node.bound_symbols)
                rebuilt: sp.Basic = node.func(
                    *(at_point(a, local) if a.has(sp.Subs) else a for a in node.args)
                )
                return rebuilt

            # Differentiate p_t(u) before inserting 1/r into dp_t/du.
            body: sp.Basic = node.expr
            if body.has(sp.Subs):
                body = at_point(body, local.union(node.variables))
            replacements = []
            for variable, point in zip(node.variables, node.point):
                if point.has(sp.Subs):
                    point = at_point(point, local)
                if derivatives and point.has(sp.Derivative):
                    if local:
                        point = differentiate(point)
                    else:
                        point = resolve(point, point.atoms(sp.Derivative))
                inputs = {
                    s: sp.sympify(substitutions[s])
                    for s in point.free_symbols - local
                    if s in substitutions
                }
                # In a point such as P_t + Integral(P_t, (P_t, 0, 1)),
                # substitute only the free P_t.
                if bound.intersection(inputs) or (
                    derivatives and point.has(sp.Derivative)
                ):
                    point = point.subs(inputs, simultaneous=True)
                else:
                    point = point.xreplace(inputs)
                # Set numerical points together with the free inputs. Setting
                # either zero first could hide 0/0 in P_r/drdt or drdt/P_r.
                if point.is_number:
                    if (
                        node is expression
                        and len(node.variables) == 1
                        and isinstance(variable, sp.Symbol)
                    ):
                        substitutions[variable] = point
                        return body
                    dummy = (
                        sp.Dummy(**variable.assumptions0) if derivatives else sp.Dummy()
                    )
                    substitutions[dummy] = point
                    point = dummy
                replacements.append((variable, point))
            # Fresh symbols rename differentiation variables without
            # changing the derivative or cancelling factors in a ratio.
            if all(
                isinstance(v, sp.Symbol)
                and isinstance(p, sp.Dummy)
                and p in substitutions
                for v, p in replacements
            ):
                if bound.intersection(node.variables):
                    return body.subs(replacements)
                return body.xreplace(dict(replacements))
            if derivatives:
                body = differentiate(body)
            # A free r in L = r*Pt must stay free inside an integral or sum
            # that happens to use r as its integration or summation variable.
            if bound:
                free = set().union(*(p.free_symbols for _, p in replacements))
                if bound.intersection(free):
                    body = body.replace(
                        lambda t: isinstance(t, (sp.Integral, sp.Sum))
                        and free.intersection(t.variables),
                        lambda t: t.as_dummy(),
                    )
            return body.subs(replacements, simultaneous=len(replacements) > 1)

        expression = at_point(expression, set())
        if derivatives:
            derivatives = expression.atoms(sp.Derivative)

    if derivatives:
        expression = resolve(expression, derivatives)
    if bound or delayed:
        # In \int_0^1 P_t dP_t, P_t is a dummy variable even if nPt was supplied.
        free = expression.free_symbols
        substitutions = {s: value for s, value in substitutions.items() if s in free}
    if (
        bound.intersection(substitutions)
        or (derivatives and expression.has(sp.Derivative))
        or (delayed and expression.has(sp.Subs))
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
