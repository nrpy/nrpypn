"""
Conservative nonspinning 1PN radial frequency and signed momentum response.

Author: Zachariah B. Etienne
        zachetie **at** gmail **dot* com
"""

from functools import lru_cache
from math import isfinite
from sys import float_info
from typing import Callable, NamedTuple, Tuple, cast

import sympy as sp

from nrpypn.NRPyPN_shortcuts import _finite_float, _normalized_orbit, div
from nrpypn.PN_Hamiltonian_NS import PN_Hamiltonian_NS


class SmallEccentricityResponse(NamedTuple):
    """Frequencies and forward and inverse gains in units of M Omega and P/M."""

    m_omega_phi: float
    m_kappa: float
    d_omega_cos_d_pt: float
    d_omega_sin_d_pr_in: float
    d_pt_d_omega_cos: float
    d_pr_in_d_omega_sin: float


_QUANTITIES = (
    "circular angular momentum",
    "radial kinetic curvature",
    "fixed-angular-momentum radial curvature",
    "radial frequency squared",
    "negative radial-angular mixed derivative",
    "azimuthal frequency",
    "radial frequency",
    "tangential gain",
    "inward radial gain",
    "inverse tangential gain",
    "inverse inward radial gain",
)


def _through_1pn(expr: sp.Expr, order: sp.Symbol) -> sp.Expr:
    """
    Keep the Newtonian and first-order terms in the formal PN parameter.

    :param expr: Expression in the formal PN parameter
    :param order: Formal PN parameter
    :return: Factored expression through first order
    """
    return cast(
        sp.Expr,
        sp.factor(expr.subs(order, 0) + order * sp.diff(expr, order).subs(order, 0)),
    )


@lru_cache(maxsize=1)
def _response_function() -> Callable[[float, float], Tuple[Tuple[float, float], ...]]:
    """
    Derive the 1PN circular values and gains and compile them with their Newtonian scales.

    :return: Function of (M/r, eta) returning (Newtonian scale, 1PN correction factor) pairs
    """
    radius, eta, order, inverse_radius = sp.symbols("R eta gamma u", positive=True)
    outward, angular = sp.symbols("w j", real=True)
    # Masses with m1 + m2 = 1 and m1 m2 = eta, so the momentum inputs are P/M.
    root = sp.sqrt(1 - 4 * eta)
    hamiltonian = PN_Hamiltonian_NS(
        div(1, 2) * (1 - root),
        div(1, 2) * (1 + root),
        [eta * outward, eta * angular / radius, sp.S.Zero],
        [sp.S.One, sp.S.Zero, sp.S.Zero],
        radius,
    )
    # Divide by mu/M to obtain the Hamiltonian for w=P_radial/mu and j=J/(M mu).
    reduced = sp.expand((hamiltonian.H_Newt + order * hamiltonian.H_NS_1PN) / eta)
    force = sp.diff(reduced, radius).subs(outward, 0)
    newtonian_j = sp.sqrt(radius)
    leading_curvature = sp.diff(force, angular).subs({order: 0, angular: newtonian_j})
    first_force = sp.diff(force, order).subs(angular, newtonian_j)
    circular_j = sp.factor(newtonian_j - order * first_force / leading_curvature)
    circular = {outward: 0, angular: circular_j}
    omega = _through_1pn(sp.diff(reduced, angular).subs(circular), order)
    kinetic = _through_1pn(sp.diff(reduced, outward, 2).subs(circular), order)
    radial = _through_1pn(sp.diff(reduced, radius, 2).subs(circular), order)
    cross = _through_1pn(sp.diff(reduced, radius, angular).subs(circular), order)
    stiffness = _through_1pn(kinetic * radial, order)
    kappa = _through_1pn(sp.sqrt(stiffness), order)

    # A tangential offset at fixed initial separation changes j by R*dPt/eta.
    # An inward radial offset changes the canonical radial momentum by -dPr/eta.
    tangential = _through_1pn(radius * cross**2 / (eta * radial), order)
    inward = _through_1pn(-cross * kinetic / (eta * kappa), order)
    # Circular values and gains in the order of _QUANTITIES, each through 1PN.
    terms = (
        circular_j,
        kinetic,
        radial,
        stiffness,
        -cross,
        omega,
        kappa,
        tangential,
        inward,
        _through_1pn(1 / tangential, order),
        _through_1pn(1 / inward, order),
    )
    pairs = []
    for term in terms:
        scale = term.subs(order, 0)
        correction = sp.cancel(term / scale).subs(order, 1)
        pairs.append(
            (
                scale.subs(radius, 1 / inverse_radius),
                sp.expand(correction.subs(radius, 1 / inverse_radius)),
            )
        )
    return cast(
        Callable[[float, float], Tuple[Tuple[float, float], ...]],
        sp.lambdify((inverse_radius, eta), pairs, "math"),
    )


def eval_small_eccentricity_response(
    qmassratio: float, r_over_m: float
) -> SmallEccentricityResponse:
    """
    Evaluate the radial frequency and signed response at the initial separation.

    Mass ratio is m2/m1 >= 1 and separation is r/M. Input momenta are
    normalized by M and the radial sign is positive inward. The angular
    frequency is M Omega_phi and the epicyclic frequency is M Omega_r.
    The forward gains map additive initial changes in tangential and
    inward radial momentum to raw cosine and sine amplitudes in M Omega.
    The phase starts at the initial momentum change and increases in time.

    The calculation uses the conservative Newtonian and 1PN ADM Hamiltonian
    near a circular nonspinning orbit. Radial derivatives hold the canonical
    angular momentum fixed. Forward and inverse gains are truncated
    separately through 1PN. The numerical checks guard the formal circular
    branch. Physical use requires a weak field and small perturbations.

    >>> result = eval_small_eccentricity_response(2, 20)
    >>> 0 < result.m_kappa < result.m_omega_phi
    True
    >>> result.d_omega_cos_d_pt > result.d_omega_sin_d_pr_in > 0
    True
    >>> from math import isclose
    >>> eta, radius = 2 / 9, 20
    >>> isclose(result.m_kappa, (1 + (eta - 9) / (2 * radius)) / radius**1.5)
    True
    >>> radial_term = (eta - 5) / (2 * radius)
    >>> isclose(result.d_omega_sin_d_pr_in * result.d_pr_in_d_omega_sin,
    ...         1 - radial_term**2)
    True
    >>> eval_small_eccentricity_response(1, 1e90).m_kappa > 0
    True

    :param qmassratio: Mass ratio q = m2/m1 >= 1
    :param r_over_m: Separation r/M, with M = m1 + m2
    :return: Both frequencies and the forward and inverse gains
    :raises ValueError: If an input is invalid, the response cannot be evaluated, or a response quantity is not positive and resolved
    """
    mass1, mass2, radius = _normalized_orbit(qmassratio, r_over_m)
    evaluate = _response_function()
    try:
        quantities = evaluate(1.0 / radius, mass1 * mass2)
    except (ArithmeticError, ValueError) as exc:
        raise ValueError("1PN circular response cannot be evaluated") from exc
    values = []
    for name, (scale, correction) in zip(_QUANTITIES, quantities):
        value = scale * correction
        if (
            not isfinite(value)
            or not value > 0
            or correction <= 64 * float_info.epsilon
        ):
            raise ValueError(f"{name} must be positive and resolved")
        values.append(float(value))
    return SmallEccentricityResponse(*values[-6:])


def small_eccentricity_correction(
    response: SmallEccentricityResponse, omega_cos: float, omega_sin: float
) -> Tuple[float, float]:
    """
    Cancel the observed-minus-secular raw frequency quadratures at launch.

    Return additive changes in (tangential, inward radial) momentum, in
    units of M. The inverse acts on both signs and is defined at zero
    initial radial momentum. A positive cosine or sine excess calls for
    decreasing its corresponding momentum. A coefficient or momentum change
    that is not real and finite raises ValueError.

    >>> response = eval_small_eccentricity_response(1, 12)
    >>> dt, dr = small_eccentricity_correction(response, 1e-5, -1e-5)
    >>> dt < 0 < dr
    True
    >>> small_eccentricity_correction(response, 0, 0) == (0, 0)
    True

    :param response: Response from eval_small_eccentricity_response
    :param omega_cos: Cosine coefficient of observed minus secular M Omega
    :param omega_sin: Sine coefficient of observed minus secular M Omega
    :return: Additive changes in P_t/M and inward P_r/M
    """
    cos_amplitude = _finite_float(omega_cos, "omega_cos")
    sin_amplitude = _finite_float(omega_sin, "omega_sin")
    return (
        _finite_float(-response.d_pt_d_omega_cos * cos_amplitude, "tangential change"),
        _finite_float(
            -response.d_pr_in_d_omega_sin * sin_amplitude, "inward radial change"
        ),
    )


if __name__ == "__main__":
    import doctest
    import sys

    results = doctest.testmod()

    if results.failed > 0:
        print(f"Doctest failed: {results.failed} of {results.attempted} test(s)")
        sys.exit(1)
    else:
        print(f"Doctest passed: All {results.attempted} test(s) passed")
