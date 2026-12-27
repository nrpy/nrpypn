"""
Evaluate quasicircular frequency, energy-balance chirp, and inward speed.

Author: Zachariah B. Etienne
        zachetie **at** gmail **dot* com
"""

from math import isfinite
from sys import float_info
from typing import NamedTuple, Tuple

import sympy as sp

from nrpypn.NRPyPN_shortcuts import _checked_spin, _normalized_orbit
from nrpypn.PN_p_r import _circular_expressions


class QuasicircularOrbit(NamedTuple):
    """Angular frequency M Omega, chirp M^2 dOmega/dt, and inward speed -dr/dt."""

    m_omega: float
    m2_domega_dt: float
    inward_dr_dt: float


Spin = Tuple[float, float, float]


def eval_quasicircular_orbit(
    qmassratio: float,
    r_over_m: float,
    chi1: Spin = (0.0, 0.0, 0.0),
    chi2: Spin = (0.0, 0.0, 0.0),
) -> QuasicircularOrbit:
    """
    Evaluate the existing circular frequency and unexpanded balance ratio.

    The mass ratio is m2/m1 >= 1, the separation is r/M, and the spin
    components are in the instantaneous NRPyPN orbital frame. As in
    PN_p_r.f_dr_dt, derivatives hold the reference mass M = m1 + m2 and
    these orbital-frame spin components fixed. The total flux includes
    the signed mass-change term. Both PN series and the
    quotient are evaluated as written, including higher-order products
    from the quotient and composition.

    For nonspinning or aligned spins, use the chirp as a slow-inspiral
    estimate in the weak field. In-plane spin components rotate relative to
    the orbital frame, so with them the chirp depends on the orbital phase
    at 2PN spin-spin order and is neither the orbit-averaged nor the
    instantaneous M^2 dOmega/dt.

    >>> orbit = eval_quasicircular_orbit(2, 30, chi2=(0, 0, 0.3))
    >>> 0 < orbit.m_omega < 30**(-1.5) and orbit.m2_domega_dt > 0
    True
    >>> orbit.inward_dr_dt > 0
    True
    >>> from math import isclose
    >>> common = eval_quasicircular_orbit(1e40, 10).m2_domega_dt * 1e40
    >>> extreme = eval_quasicircular_orbit(1e159, 10).m2_domega_dt * 1e159
    >>> isclose(common, extreme, rel_tol=1e-12)
    True
    >>> eval_quasicircular_orbit(1e159, 1e30)
    Traceback (most recent call last):
    ...
    ValueError: M Omega, inward speed and chirp must be finite normal positive floats

    :param qmassratio: Mass ratio q = m2/m1 >= 1
    :param r_over_m: Separation r/M, with M = m1 + m2
    :param chi1: Dimensionless spin vector of object 1
    :param chi2: Dimensionless spin vector of object 2
    :return: M Omega, M^2 dOmega/dt, and -dr/dt
    :raises ValueError: If an input is invalid, the inspiral branch cannot be evaluated, or an output is below the normal float range
    """
    masses_and_radius = _normalized_orbit(qmassratio, r_over_m)
    # Keep the exponent range through F / D. The individual flux can be
    # subnormal in machine precision even when the chirp is a normal float.
    # Substituting into the exact expressions evaluates rational coefficients,
    # pi, and EulerGamma at 32 digits rather than in double precision.
    inputs = tuple(
        sp.Float(value, 32)
        for value in (
            *masses_and_radius,
            *_checked_spin(chi1, "chi1"),
            *_checked_spin(chi2, "chi2"),
        )
    )
    mass1, mass2, radius = inputs[:3]

    # With R = r/M, the circular series give M\Omega, -d(M\Omega)/dR
    # and p_t. Energy balance gives the inspiral speed directly, so the
    # chirp calculation skips the final expression for p_r.
    symbols, circular, balance, _ = _circular_expressions()
    values = dict(zip(symbols, inputs))
    try:
        omega, negative_slope, p_t = (
            sp.N(expression.xreplace(values), 32) for expression in circular
        )
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError("circular frequency or momentum cannot be evaluated") from exc
    m_omega = float(omega)
    if not isfinite(m_omega) or m_omega <= 0:
        raise ValueError("M Omega must be finite and positive")
    inverse_radius = 1 / radius
    roundoff = 64.0 * float_info.epsilon
    slope_floor = roundoff * 1.5 * inverse_radius ** sp.Rational(5, 2)
    if not negative_slope.is_finite or not negative_slope > slope_floor:
        raise ValueError("circular frequency must decrease with resolved slope")
    if not p_t.is_finite:
        raise ValueError("circular tangential momentum must be finite")
    values = dict(zip(symbols, (*inputs, p_t, omega)))
    try:
        radial_partial, momentum_term, flux = (
            sp.N(expression.xreplace(values), 32) for expression in balance
        )
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError(
            "circular energy derivative or flux cannot be evaluated"
        ) from exc
    if not flux.is_finite or flux <= 0.0:
        raise ValueError("total flux must be finite and positive")
    energy_derivative = radial_partial + momentum_term
    energy_scale = (
        abs(radial_partial)
        + abs(momentum_term)
        + 0.5 * mass1 * mass2 * inverse_radius * inverse_radius
    )
    if (
        not energy_derivative.is_finite
        or not energy_derivative > roundoff * energy_scale
    ):
        raise ValueError("circular energy derivative must be positive and resolved")
    # Ramos-Buades et al. (arXiv:1810.00036v2), Eqs. (2.13)-(2.14), give
    #   v_{\rm in} = -dr/dt = (\dot E_{\rm GW} + \dot M) / (dH_{\rm circ}/dr).
    # Differentiate the frequency series (A1) at fixed reference mass
    # and orbital-frame spins to obtain the chirp along this sequence,
    #   M^2 \dot{\Omega} = [-d(M\Omega)/dR] v_{\rm in}.
    inward_speed = flux / energy_derivative
    chirp = negative_slope * inward_speed
    result = QuasicircularOrbit(m_omega, float(chirp), float(inward_speed))
    # A subnormal float would lose relative precision, so require normal floats.
    if not all(isfinite(value) and value >= float_info.min for value in result):
        raise ValueError(
            "M Omega, inward speed and chirp must be finite normal positive floats"
        )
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
