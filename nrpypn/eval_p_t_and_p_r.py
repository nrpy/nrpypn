"""
Numerical evaluation of the tangential and radial momenta P_t and P_r.

eval__P_t__and__P_r substitutes the mass ratio, separation, and spins into the
PN_p_t and PN_p_r expressions; test_results_against_trusted compares its
results with stored physical cases.

Author:  Zachariah B. Etienne
         zachetie **at** gmail **dot* com
"""

from collections import namedtuple
from math import isfinite
from typing import Dict, Tuple

import sympy as sp

from nrpypn.NRPyPN_shortcuts import (
    _checked_spin,
    _finite_float,
    _normalized_masses,
    drdt,
)
from nrpypn.PN_p_r import _circular_expressions


def eval__P_t__and__P_r(
    qmassratio: float,
    nr: float,
    nchi1x: float,
    nchi1y: float,
    nchi1z: float,
    nchi2x: float,
    nchi2y: float,
    nchi2z: float,
) -> Tuple[float, float]:
    """
    Evaluate P_t and P_r numerically.

    :param qmassratio: mass ratio q >= 1
    :param nr: Orbital separation (total coordinate distance between black holes)
    :param nchi1x: x-component of the dimensionless spin vector for BH 1
    :param nchi1y: y-component of the dimensionless spin vector for BH 1
    :param nchi1z: z-component of the dimensionless spin vector for BH 1
    :param nchi2x: x-component of the dimensionless spin vector for BH 2
    :param nchi2y: y-component of the dimensionless spin vector for BH 2
    :param nchi2z: z-component of the dimensionless spin vector for BH 2
    :return: Tuple containing the numerical values for P_t (the tangential momentum) and P_r (the radial momentum)
    :raises ValueError: If inputs are outside the physical domain or any of M Omega, dH_circ/dr, or total energy and horizon mass flux is non-positive

    >>> p_t, p_r = eval__P_t__and__P_r(1.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    >>> p_t > 0.0 and p_r > 0.0
    True
    >>> _, weak_field_p_r = eval__P_t__and__P_r(1.0, 1e65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    >>> 7.99e-196 < weak_field_p_r < 8.01e-196
    True
    >>> eval__P_t__and__P_r(1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    Traceback (most recent call last):
        ...
    ValueError: M Omega must be positive
    >>> eval__P_t__and__P_r(1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    Traceback (most recent call last):
        ...
    ValueError: circular energy derivative dH_circ/dr must be positive
    >>> eval__P_t__and__P_r(2.0, 0.1, 0.0, 0.0, -0.99, 0.0, 0.0, -0.99)
    Traceback (most recent call last):
        ...
    ValueError: total energy and horizon mass flux must be positive
    """
    # In units of M = m_1 + m_2, the inputs to the circular series are
    # m_1/M, m_2/M, r/M and the Cartesian components of \chi_1 and \chi_2.
    masses = _normalized_masses(qmassratio)
    spin1 = _checked_spin((nchi1x, nchi1y, nchi1z), "chi1")
    spin2 = _checked_spin((nchi2x, nchi2y, nchi2z), "chi2")
    symbols, (omega_expr, _, pt_expr), balance, pr_expr = _circular_expressions()
    try:
        inputs = tuple(sp.Float(value, 32) for value in (*masses, nr, *spin1, *spin2))
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError("Cannot evaluate the orbital parameters") from exc
    values: Dict[sp.Expr, sp.Expr] = dict(zip(symbols, inputs))

    def evaluate(expression: sp.Expr) -> sp.Expr:
        """
        Evaluate one orbital quantity with the current substitutions.

        :param expression: Symbolic expression for the orbital quantity
        :return: Real, finite value at 32-digit working precision
        :raises ValueError: If the expression cannot be evaluated to a finite real number
        """
        try:
            result: sp.Expr = sp.N(expression.xreplace(values), 32)
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise ValueError("Cannot evaluate the circular orbit") from exc
        if not result.is_real or not result.is_finite:
            raise ValueError("Orbital quantities must be real and finite")
        return result

    # On the circular sequence P_r = 0 and P_t = p_t(r). Check M\Omega
    # before taking the fractional power x = (M\Omega)^{2/3} in the flux.
    p_t = evaluate(pt_expr)
    omega = evaluate(omega_expr)
    if omega <= 0:
        raise ValueError("M Omega must be positive")

    # Differentiate H_{\rm circ} of Ramos-Buades et al. (arXiv:1810.00036v2,
    # Eq. (2.11)) along the circular sequence, holding the spins fixed,
    #   dH_{\rm circ}/dr = \partial_r H + (\partial_{P_t} H)(dp_t/dr).
    # The two terms are radial_partial and momentum_term, respectively.
    values = dict(zip(symbols, (*inputs, p_t, omega)))
    radial_partial, momentum_term, flux_expr = balance
    energy_derivative = evaluate(radial_partial) + evaluate(momentum_term)
    if energy_derivative <= 0:
        raise ValueError("circular energy derivative dH_circ/dr must be positive")

    # The horizon term \dot M can be negative. The positivity check
    # applies to the sum F = \dot E_{\rm GW} + \dot M.
    flux = evaluate(flux_expr)
    if flux <= 0:
        raise ValueError("total energy and horizon mass flux must be positive")

    # Energy balance (Ramos-Buades et al., Eqs. (2.13)-(2.14), and
    # Ajith et al., arXiv:0709.0093v3, Eq. (A.2)) gives the inward speed
    #   drdt = -\dot r = F / (dH_{\rm circ}/dr).
    # Keep F in SymPy until after division. F alone can round to zero
    # in binary64 even when the inward speed and both momenta are normal.
    values[drdt] = flux / energy_derivative
    p_r = evaluate(pr_expr)
    return _finite_float(p_t, "P_t"), _finite_float(p_r, "P_r")


def test_results_against_trusted() -> None:
    """
    Test the function eval__P_t__and__P_r against trusted values.

    :raises ValueError: If the relative error exceeds the tolerance for either p_t or p_r.
    """
    bbh_params = namedtuple(
        "bbh_params",
        [
            "q",
            "d",
            "chi1x",
            "chi1y",
            "chi1z",
            "chi2x",
            "chi2y",
            "chi2z",
            "tr_p_t",
            "tr_p_r",
        ],
    )
    # Trusted values of the cases with spin were updated after correcting:
    #   (1) the cubic-in-spin Hamiltonian (Levi & Steinhoff, arXiv:1410.2601, Eq. 3.12),
    #       which changes p_t and p_r;
    #   (2) the signs of the in-plane-spin groups of p_r; and
    #   (3) the misaligned-spin in-plane coupling in 2.5PN horizon absorption b_5_Mdot
    #       (Poisson 2004, arXiv:gr-qc/0407050; Chatziioannou, Poisson, & Yunes 2013,
    #       arXiv:1211.1686), which changes p_r only for cases with nonzero
    #       chi_Az * (chi_Ax^2 + chi_Ay^2).
    # The S1.p2 slip in the 3PN S1S2 Hamiltonian does not change these values.
    case_dict: Dict[str, bbh_params] = {
        "Mass ratio q=2, chi1= (0,0,0); chi2=(-0.3535, 0.3535, 0.5), radial separation r=10.8": bbh_params(
            q=2.0,
            d=10.8,
            chi1x=0,
            chi1y=0,
            chi1z=0,
            chi2x=-0.3535,
            chi2y=0.3535,
            chi2z=0.5,
            tr_p_t=0.0793500403866190,
            tr_p_r=0.0005456073139561182,
        ),
        "Mass ratio q=8, chi1= (0, 0, 0.5); chi2=(0, 0, 0.5), radial separation r=11": bbh_params(
            q=8.0,
            d=11.0,
            chi1x=0,
            chi1y=0,
            chi1z=0.5,
            chi2x=0,
            chi2y=0,
            chi2z=0.5,
            tr_p_t=0.03455024367232329,
            tr_p_r=0.00009757078773996347,
        ),
        "Mass ratio q=1.5, chi1= (0,0,-0.6); chi2=(0,0,0.6), radial separation r=10.8": bbh_params(
            q=1.5,
            d=10.8,
            chi1x=0,
            chi1y=0,
            chi1z=-0.6,
            chi2x=0,
            chi2y=0,
            chi2z=0.6,
            tr_p_t=0.08685599881198672,
            tr_p_r=0.000677041836061852,
        ),
        "Mass ratio q=4, chi1= (0,0,-0.8); chi2=(0,0,0.8), radial separation r=11": bbh_params(
            q=4,
            d=11,
            chi1x=0,
            chi1y=0,
            chi1z=-0.8,
            chi2x=0,
            chi2y=0,
            chi2z=0.8,
            tr_p_t=0.05580876088970232,
            tr_p_r=0.00025117768554259594,
        ),
        "Mass ratio q=1, chi1=chi2=(0,0,0), radial separation r=12": bbh_params(
            q=1,
            d=12,
            chi1x=0,
            chi1y=0,
            chi1z=0,
            chi2x=0,
            chi2y=0,
            chi2z=0,
            tr_p_t=0.0850940927209620,
            tr_p_r=0.0005398602170955123,
        ),
        "Mass ratio q=1.391, chi1=(0.4381,-0.221,0.314), chi2=(-0.1,0.4,-0.26), radial separation r=8.124981": bbh_params(
            q=1.391,
            d=8.124981,
            chi1x=0.4381,
            chi1y=-0.221,
            chi1z=0.314,
            chi2x=-0.1,
            chi2y=0.4,
            chi2z=-0.26,
            tr_p_t=0.1089395942089403,
            tr_p_r=0.0020741582789374894,
        ),
    }

    for key, value in sorted(case_dict.items()):
        p_t, p_r = eval__P_t__and__P_r(
            qmassratio=value.q,
            nr=value.d,
            nchi1x=value.chi1x,
            nchi1y=value.chi1y,
            nchi1z=value.chi1z,
            nchi2x=value.chi2x,
            nchi2y=value.chi2y,
            nchi2z=value.chi2z,
        )
        if not (isfinite(p_t) and isfinite(p_r)):
            raise ValueError(
                f"Error: evaluated momenta must be finite (got P_t={p_t}, P_r={p_r})"
            )
        rel_error_p_t = abs(value.tr_p_t - p_t) / abs(value.tr_p_t)
        rel_error_p_r = abs(value.tr_p_r - p_r) / abs(value.tr_p_r)
        tol = 1.0e-13
        if not rel_error_p_t <= tol:
            raise ValueError(
                f"Error: p_t relative error ({rel_error_p_t}) too large, when compared with trusted value"
            )
        if not rel_error_p_r <= tol:
            raise ValueError(
                f"Error: p_r relative error ({rel_error_p_r}) too large, when compared with trusted value"
            )
        print(value.tr_p_t, value.tr_p_r, key)
        print(p_t, p_r, key)
        print(rel_error_p_t, rel_error_p_r)


if __name__ == "__main__":
    import doctest
    import sys

    results = doctest.testmod()
    if results.failed > 0:
        print(f"Doctest failed: {results.failed} of {results.attempted} test(s)")
        sys.exit(1)
    else:
        print(f"Doctest passed: All {results.attempted} test(s) passed")
