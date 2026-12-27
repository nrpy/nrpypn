"""
Radial momentum p_r through 3.5PN order.

As documented in the NRPyPN notebook
PN-p_r.ipynb, this Python script
generates the expression for the radial
component of momentum p_r up to and
including terms at 3.5PN order.
It largely follows the technique of
 Ramos-Buades, Husa, and Pratten (2018)
   https://arxiv.org/abs/1810.00036
with two departures in the closed-form
expression; see f_p_r.

Author:  Zach Etienne
         zachetie **at** gmail **dot* com
"""

from functools import lru_cache
from typing import List, Optional, Tuple

import nrpy.indexedexp as ixp
import nrpy.validate_expressions.validate_expressions as ve
import sympy as sp  # SymPy: The Python computer algebra package upon which NRPy+ depends

# NRPyPN: shortcuts for e.g., vector operations
from nrpypn import NRPyPN_shortcuts as pn
from nrpypn.NRPyPN_shortcuts import Pr, Pt, div
from nrpypn.PN_dE_GW_dt_and_dM_dt import PN_dE_GW_dt_and_dM_dt
from nrpypn.PN_Hamiltonian_NS import PN_Hamiltonian_NS
from nrpypn.PN_Hamiltonian_SO import PN_Hamiltonian_SO
from nrpypn.PN_Hamiltonian_SS import PN_Hamiltonian_SS
from nrpypn.PN_Hamiltonian_SSS import PN_Hamiltonian_SSS
from nrpypn.PN_MOmega import PN_MOmega
from nrpypn.PN_p_t import PN_p_t

_N12_PLANE: List[sp.Expr] = [sp.Integer(1), sp.Integer(0), sp.Integer(0)]


def _plane_hamiltonian(
    m1: sp.Expr,
    m2: sp.Expr,
    *,
    S1U: List[sp.Expr],
    S2U: List[sp.Expr],
    r: sp.Expr,
) -> sp.Expr:
    """
    Assemble the Hamiltonian for instantaneous motion in the xy plane.

    Pass the exact canonical plane unit vectors n12 = (1, 0, 0),
    n21 = (-1, 0, 0) and momenta p1 = (-Pr, Pt, 0), p2 = (Pr, -Pt, 0)
    directly to each Hamiltonian constructor rather than substituting
    caller-supplied vectors afterward.

    :param m1: Mass of object 1
    :param m2: Mass of object 2
    :param S1U: Spin vector of object 1
    :param S2U: Spin vector of object 2
    :param r: Separation between object 1 and object 2 (dimensionless r/M with M = m1 + m2 = 1)
    :return: Hamiltonian in terms of Pt and Pr, with p1 = (-Pr, Pt, 0), p2 = -p1, n12 = (1, 0, 0), and n21 = (-1, 0, 0)
    """
    n21_plane: List[sp.Expr] = [sp.Integer(-1), sp.Integer(0), sp.Integer(0)]
    p1_plane: List[sp.Expr] = [-Pr, Pt, sp.Integer(0)]
    p2_plane: List[sp.Expr] = [Pr, -Pt, sp.Integer(0)]

    H_NS = PN_Hamiltonian_NS(m1, m2, p1_plane, _N12_PLANE, r)
    hamiltonian: sp.Expr = H_NS.H_Newt + H_NS.H_NS_1PN + H_NS.H_NS_2PN + H_NS.H_NS_3PN

    H_SO = PN_Hamiltonian_SO(
        m1, m2, _N12_PLANE, n21_plane, S1U, S2U, p1_plane, p2_plane, r
    )
    hamiltonian += H_SO.H_SO_1p5PN + H_SO.H_SO_2p5PN + H_SO.H_SO_3p5PN

    H_SS = PN_Hamiltonian_SS(
        m1, m2, _N12_PLANE, n21_plane, S1U, S2U, p1_plane, p2_plane, r
    )
    hamiltonian += H_SS.H_SS_2PN + H_SS.H_SS_S1S2_3PN + H_SS.H_SS_S1sq_S2sq_3PN

    H_SSS = PN_Hamiltonian_SSS(
        m1, m2, _N12_PLANE, n21_plane, S1U, S2U, p1_plane, p2_plane, r
    )
    hamiltonian += H_SSS.H_SSS_3PN
    return hamiltonian


def _circular_balance(
    hamiltonian: sp.Expr,
    m1: sp.Expr,
    m2: sp.Expr,
    n12U: List[sp.Expr],
    chi1U: List[sp.Expr],
    *,
    chi2U: List[sp.Expr],
    S1U: List[sp.Expr],
    S2U: List[sp.Expr],
    r: sp.Expr,
    flux_frequency: Optional[sp.Expr] = None,
) -> Tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    """
    Return circular momentum, frequency, energy derivative terms, and total flux.

    Leave Pt symbolic in the energy derivative for callers that evaluate the
    tangential momentum separately. A separate frequency symbol lets a numerical
    caller check the circular frequency before evaluating the flux.

    :param hamiltonian: Hamiltonian from _plane_hamiltonian
    :param m1: Mass of object 1
    :param m2: Mass of object 2
    :param n12U: Unit vector (x1 - x2)/r12, from object 2 to object 1
    :param chi1U: Dimensionless spin vector of object 1
    :param chi2U: Dimensionless spin vector of object 2
    :param S1U: Spin vector of object 1
    :param S2U: Spin vector of object 2
    :param r: Separation between object 1 and object 2
    :param flux_frequency: Frequency passed to the flux; None uses M Omega
    :return: Circular p_t, M Omega, partial H/partial r at fixed Pt and dH/dPt dp_t/dr (both at Pr = 0), and the total flux
    """
    # Ramos-Buades, Husa & Pratten (arXiv:1810.00036v2) give M\Omega(r)
    # in Eq. (A1) and p_t(r) in Eq. (A2). PN_MOmega and PN_p_t document
    # the corrections to the printed 3.5PN series.
    p_t = PN_p_t(m1, m2, chi1U, chi2U, r).p_t

    # In Eq. (2.11), H_{\rm circ}(r) = H(r, P_r=0, P_t=p_t(r)).
    # Keep P_t independent of r during partial differentiation. The
    # second term restores the r dependence along the circular sequence,
    #   dH_{\rm circ}/dr = \partial_r H + (\partial_{P_t} H)(dp_t/dr).
    h_circ = hamiltonian.subs(Pr, sp.S.Zero)
    radial_partial = sp.diff(h_circ, r)
    momentum_term = sp.diff(h_circ, Pt) * sp.diff(p_t, r)

    # Retain the signed horizon term in Eqs. (2.13)-(2.14),
    #   (dH_{\rm circ}/dr) \dot r = -(\dot E_{\rm GW} + \dot M).
    m_omega = PN_MOmega(m1, m2, chi1U, chi2U, r).MOmega
    flux = PN_dE_GW_dt_and_dM_dt(
        m_omega if flux_frequency is None else flux_frequency, m1, m2, n12U, S1U, S2U
    ).dE_GW_dt_plus_dM_dt
    return p_t, m_omega, radial_partial, momentum_term, flux


def _closed_form_p_r(
    m1: sp.Expr,
    m2: sp.Expr,
    chi1U: List[sp.Expr],
    chi2U: List[sp.Expr],
    r: sp.Expr,
    dr_dt: sp.Expr,
) -> sp.Expr:
    """
    Assemble the closed-form 3.5PN radial momentum expression from dr_dt.

    :param m1: Mass of object 1
    :param m2: Mass of object 2
    :param chi1U: Dimensionless spin vector of object 1
    :param chi2U: Dimensionless spin vector of object 2
    :param r: Separation between object 1 and object 2 (dimensionless r/M with M = m1 + m2 = 1)
    :param dr_dt: Inward radial drift -dr/dt
    :return: Closed-form radial momentum expression
    """
    q = m2 / m1  # It is assumed that q >= 1, so m2 >= m1.
    chi1x = chi1U[0]
    chi1y = chi1U[1]
    chi1z = chi1U[2]
    chi2x = chi2U[0]
    chi2y = chi2U[1]
    chi2z = chi2U[2]
    # Ramos-Buades et al. (arXiv:1810.00036v2), Eqs. (2.15)-(2.16),
    # linearize Hamilton's equation about P_r = 0. Here p_{1x} = -P_r,
    # so dr_dt = -\dot r = \partial_{P_r} H. At P_r=0 and P_t=p_t(r) let
    #   A = \partial_{P_r} H,   B = \partial_{P_r}^2 H.
    # Solving dr_dt \simeq A + B P_r gives P_r \simeq (A - dr_dt)/(-B).
    # The r^{-7/2} and r^{-4} spin terms in p_r_num come from A.
    # The denominator retains terms in -B through r^{-7/2} (see PN_p_r.f_p_r).
    # The factors 5q+3 and 3q+5 in the cubic terms follow from the
    # -9/4 coefficient of the m_1/m_2 term in Levi & Steinhoff
    # (arXiv:1410.2601v3), Eq. (3.12), including the exchanged labels.
    # fmt: off
    p_r_num = (-dr_dt
               +(+(6*q+13)*q**2*chi1x*chi2y/(4*(q+1)**4)
                 +(6*q+ 1)*q**2*chi2x*chi2y/(4*(q+1)**4)
                 +chi1y*(+q*(   q+6)*chi1x/(4*(q+1)**4)
                         +q*(13*q+6)*chi2x/(4*(q+1)**4)))/r**div(7,2)
               +(+chi1z*(-3*q   *(5*q+3)*chi1x*chi2y/(2*(q+1)**4)
                         +3*q**2*(3*q+5)*chi2x*chi2y/(2*(q+1)**4))
                 +chi1y*chi2z*(-3*q**2*(3*q+5)*chi2x/(2*(q+1)**4)
                               +3*q   *(5*q+3)*chi1x/(2*(q+1)**4)))/r**4)
    p_r_den = (-(q+1)**2/q - (-7*q**2-15*q-7)/(2*q*r)
               -(47*q**4 + 229*q**3 + 363*q**2 + 229*q + 47)/(8*q*(q+1)**2*r**2)
               -(+( 4*q**2 + 11*q + 12)*chi1z/(4*q*(q+1))
                 +(12*q**2 + 11*q +  4)*chi2z/(4*  (q+1)))/r**div(5,2)
               -(+(- 53*q**5 - 357*q**4 - 1097*q**3 - 1486*q**2 - 842*q - 144)*chi1z/(16*q*(q+1)**4)
                 +(-144*q**5 - 842*q**4 - 1486*q**3 - 1097*q**2 - 357*q -  53)*chi2z/(16  *(q+1)**4))/r**div(7,2)
               -(+(  q**2 + 9*q + 9)*chi1x**2/(2*q*(q+1)**2)
                 +(3*q**2 + 5*q + 3)*chi2x*chi1x/((q+1)**2)
                 +(3*q**2 + 8*q + 3)*chi1y*chi2y/(2*(q+1)**2)
                 -9*q**2*chi2y**2/(4*(q+1))
                 +(3*q**2 + 8*q + 3)*chi1z*chi2z/(2*(q+1)**2)
                 -9*q**2*chi2z**2/(4*(q+1))
                 +(9*q**3 + 9*q**2 + q)*chi2x**2/(2*(q+1)**2)
                 +(-363*q**6 - 2608*q**5 - 7324*q**4 - 10161*q**3 - 7324*q**2 - 2608*q - 363)/(48*q*(q+1)**4)
                 -9*chi1y**2/(4*q*(q+1))
                 -9*chi1z**2/(4*q*(q+1)) - sp.pi**2/16)/r**3)
    # fmt: on
    result: sp.Expr = p_r_num / p_r_den
    return result


_Expressions = Tuple[sp.Expr, sp.Expr, sp.Expr]


@lru_cache(maxsize=1)
def _circular_expressions() -> (
    Tuple[Tuple[sp.Expr, ...], _Expressions, _Expressions, sp.Expr]
):
    """
    Cache the fixed-plane expressions for the momentum and chirp evaluators.

    Keep M Omega symbolic in the flux and the inward speed symbolic in
    the radial momentum so each can be substituted after evaluation.

    :return: Symbols (m1, m2, r, chi1U and chi2U components, Pt, M Omega),
        the circular quantities (M Omega, -d(M Omega)/dr, p_t), the balance
        terms (partial H/partial r at fixed Pt, dH/dPt dp_t/dr, flux),
        and p_r as a function of drdt
    """
    m1, m2, r = pn.m1, pn.m2, pn.r
    chi1U, chi2U = pn.chi1U, pn.chi2U
    S1U, S2U = pn.S1U, pn.S2U

    # Use the same instantaneous frame for H and the flux, with
    # \hat{n}_{12} = \hat{x} and \hat{\ell} = \hat{z}. Leave M\Omega
    # as a symbol in the flux so we evaluate the frequency series once.
    frequency = sp.Symbol("m_omega", positive=True)
    h_plane = _plane_hamiltonian(m1, m2, S1U=S1U, S2U=S2U, r=r)
    tangential, omega, radial_partial, momentum_term, flux = _circular_balance(
        h_plane,
        m1,
        m2,
        _N12_PLANE,
        chi1U,
        chi2U=chi2U,
        S1U=S1U,
        S2U=S2U,
        r=r,
        flux_frequency=frequency,
    )
    # Substitute S_A^i = m_A^2 \chi_A^i in the Hamiltonian derivatives and
    # flux (Ajith et al., arXiv:0709.0093v3, Eq. (A.8)). The series for
    # p_t, M\Omega and p_r already use \chi_A^i.
    spins = dict(
        zip(S1U + S2U, [m1**2 * chi for chi in chi1U] + [m2**2 * chi for chi in chi2U])
    )

    # Both p_r and the chirp use the inward speed v_{\rm in} = -dr/dt.
    # With M fixed, the chain rule gives the minus sign in the chirp,
    #   M^2 \dot{\Omega} = [-d(M\Omega)/d(r/M)] v_{\rm in}.
    return (
        (m1, m2, r, *chi1U, *chi2U, Pt, frequency),
        (omega, -sp.diff(omega, r), tangential),
        (
            radial_partial.xreplace(spins),
            momentum_term.xreplace(spins),
            flux.xreplace(spins),
        ),
        _closed_form_p_r(m1, m2, chi1U, chi2U, r, pn.drdt),
    )


class PN_p_r:
    """
    Construct the radial momentum p_r in the instantaneous xy plane.

    The separation points along +x and body 1 has momentum (-Pr, Pt, 0).

    Core class functions:
    f_dr_dt(Htot_xyplane_binary, m1,m2, n12U, chi1U,chi2U, S1U,S2U, r)
        Given Htot_xyplane_binary and other standard input parameters, compute
        dr_dt = -dr/dt (minus the radial velocity) and store to class variable of the same name.

    f_p_r_alternative__use_fullHam(m1,m2, chi1U,chi2U, S1U,S2U, r)
          Compute p_r using the full Hamiltonian, without truncating
          higher-order terms self-consistently.

    f_p_r(m1,m2, chi1U,chi2U, S1U,S2U, r)
          Compute p_r and store to class variable of the same name.
    """

    def __init__(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        chi1U: List[sp.Expr],
        chi2U: List[sp.Expr],
        S1U: List[sp.Expr],
        S2U: List[sp.Expr],
        r: sp.Expr,
        use_alternative_approach_for_p_r: bool = False,
    ):
        self.Htot_xyplane_binary: sp.Expr = sp.sympify(0)
        self.dr_dt: sp.Expr = sp.sympify(0)
        self.p_r: sp.Expr = sp.sympify(0)

        if use_alternative_approach_for_p_r:
            self.f_p_r_alternative__use_fullHam(m1, m2, chi1U, chi2U, S1U, S2U, r)
        else:
            self.f_p_r(m1, m2, chi1U, chi2U, S1U, S2U, r)

    #################################
    #################################

    # Step 1: Construct full Hamiltonian
    #         expression for a binary instantaneously
    #         orbiting on the xy plane, store
    #         result to Htot_xyplane_binary
    def f_Htot_xyplane_binary(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        S1U: List[sp.Expr],
        S2U: List[sp.Expr],
        r: sp.Expr,
    ) -> None:
        """
        Compute the Hamiltonian for a binary system orbiting instantaneously on the xy plane.

        Store it to the class variable
        Htot_xyplane_binary.

        :param m1: Mass of object 1
        :param m2: Mass of object 2
        :param S1U: Spin vector of object 1
        :param S2U: Spin vector of object 2
        :param r: Separation between object 1 and object 2
        """
        self.Htot_xyplane_binary = _plane_hamiltonian(m1, m2, S1U=S1U, S2U=S2U, r=r)

    # Function for computing dr/dt
    def f_dr_dt(
        self,
        Htot_xyplane_binary: sp.Expr,
        m1: sp.Expr,
        m2: sp.Expr,
        n12U: List[sp.Expr],
        chi1U: List[sp.Expr],
        chi2U: List[sp.Expr],
        S1U: List[sp.Expr],
        S2U: List[sp.Expr],
        r: sp.Expr,
    ) -> None:
        """
        Compute dr_dt = -dr/dt (minus the radial velocity).

        Use Htot_xyplane_binary (computed
        above) and other standard input
        parameters, and store the result to the class
        variable of the same name. The symbol Pt
        remains symbolic in self.dr_dt so numerical
        callers can substitute the tangential momentum
        separately. Assumes unit total mass M = m1 + m2 = 1.

        :param Htot_xyplane_binary: Hamiltonian computed by f_Htot_xyplane_binary
        :param m1: Mass of object 1
        :param m2: Mass of object 2
        :param n12U: Unit vector (x1 - x2)/r12, from object 2 to object 1
        :param chi1U: Dimensionless spin vector of object 1
        :param chi2U: Dimensionless spin vector of object 2
        :param S1U: Spin vector of object 1
        :param S2U: Spin vector of object 2
        :param r: Separation between object 1 and object 2
        """
        _, _, radial_partial, momentum_term, flux = _circular_balance(
            Htot_xyplane_binary, m1, m2, n12U, chi1U, chi2U=chi2U, S1U=S1U, S2U=S2U, r=r
        )
        self.dr_dt = flux / (radial_partial + momentum_term)

    # Next we compute p_r as a function of dr_dt (unknown) and known quantities using
    # p_r  approx [dr_dt - (partial_H/partial_{p_r})|_{p_r=0}] * [(partial^2_{H}/partial_{p_r^2})|_{p_r=0}]^{-1}
    def f_p_r_alternative__use_fullHam(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        chi1U: List[sp.Expr],
        chi2U: List[sp.Expr],
        S1U: List[sp.Expr],
        S2U: List[sp.Expr],
        r: sp.Expr,
    ) -> None:
        """
        Compute p_r from the full Hamiltonian and store it to the class variable p_r.

        The symbol Pt remains symbolic in self.dr_dt and self.p_r.
        Assumes unit total mass M = m1 + m2 = 1.

        Basic equation for p_r can be written in the
          form:
         p_r  approx [dr_dt - (partial_H/partial_{p_r})|_{p_r=0}] * [(partial^2_{H}/partial_{p_r^2})|_{p_r=0}]^{-1},
          where p_r is minus the outward radial momentum and
        dr_dt = -dr/dt = [dE_{rm GW}/dt + dM/dt] * [dH_{circ} / dr]^{-1},
         and
        H_{circ} = Htot_xyplane_binary|_{p_r=0}
         -> [dH_{circ}(r,p_t(r)) / dr] = partial_{H(p_r=0)}/partial_r
                   + partial_{H(p_r=0)}/partial_{p_t} partial_{p_t}/partial_r.
         Here,
         * the expression for p_t is given by PN_p_t.py
         * the expression for [dE_{rm GW}/dt + dM/dt] is given by
                   PN_dE_GW_dt_and_dM_dt.py
           + Since [dE_{rm GW}/dt + dM/dt] is a function of MOmega,
           we also need input from the PN_MOmega.py Python module.

        :param m1: Mass of object 1
        :param m2: Mass of object 2
        :param chi1U: Dimensionless spin vector of object 1
        :param chi2U: Dimensionless spin vector of object 2
        :param S1U: Spin vector of object 1
        :param S2U: Spin vector of object 2
        :param r: Separation between object 1 and object 2
        """
        self.f_Htot_xyplane_binary(m1, m2, S1U, S2U, r)
        self.f_dr_dt(
            self.Htot_xyplane_binary, m1, m2, _N12_PLANE, chi1U, chi2U, S1U, S2U, r
        )

        dHdpr_przero = sp.diff(self.Htot_xyplane_binary, Pr).subs(Pr, sp.sympify(0))
        d2Hdpr2_przero = sp.diff(sp.diff(self.Htot_xyplane_binary, Pr), Pr).subs(
            Pr, sp.sympify(0)
        )
        self.p_r = (self.dr_dt - dHdpr_przero) / (d2Hdpr2_przero)

    def f_p_r(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        chi1U: List[sp.Expr],
        chi2U: List[sp.Expr],
        S1U: List[sp.Expr],
        S2U: List[sp.Expr],
        r: sp.Expr,
    ) -> None:
        """
        Compute p_r with the approach of Ramos-Buades, Husa, and Pratten (2018).

        The symbol Pt remains symbolic in self.dr_dt and self.p_r.
        Assumes unit total mass M = m1 + m2 = 1, with r = r_phys / M.

        Transcribed from Eq 2.16 of
        Ramos-Buades, Husa, and Pratten (2018),
          https://arxiv.org/abs/1810.00036

        Departures from the transcription, with their history:
        * Cubic-in-spin coefficient. Four monomials of the r^(-4) group have the factors
          (5q+3) and (3q+5) where the paper has (5q+2) and (2q+5), from the coefficient -9/4
          of the m1/m2 block of the spin-spin-spin Hamiltonian (see PN_Hamiltonian_SSS.py,
          which records the history; the paper, and the nrpytutorial notebook PN-p_r.ipynb,
          whose displayed equation is taken from the paper's LaTeX source and which also holds
          a third version labelled as taken from the authors' Mathematica notebook, all have
          the factors (5q+2), (2q+5)).
        * Sign of the in-plane-spin groups. Both groups (r^(-7/2) and r^(-4)) have the sign
          that Hamilton's equation for the Hamiltonian of this module requires, with
          dr_dt = (dE_GW/dt + dM/dt) / (dH_circ/dr) > 0 (minus the radial velocity), so that
          the result agrees with the full-Hamiltonian route
          (use_alternative_approach_for_p_r=True) through the orders kept. The nrpytutorial
          (PN-p_r.ipynb and PN_p_r.py) has the opposite sign, as the paper's equation prints
          it, while using the same positive dr_dt; this is probably a convention mismatch
          that the tutorial did not catch (not verified against the paper's conventions).
          The saved output of the tutorial's comparison of the two routes (PN-p_r.ipynb) is for
          one random state (seed 0), with a relative difference of 3.9e-3 that the notebook
          does not analyze; with these corrections the same state gives 8.6e-4. The tutorial's
          comparison against Table V of the paper prints a good or not-good label for both
          routes, decided by the full-Hamiltonian route alone: good if
          |pub0 - full|/pub0 <= |pub0 - pub1|/pub1, where pub0 and pub1 are the printed
          iteration-0 and iteration-1 values. It does not test the closed form and asserts
          nothing. For Table V IDs 21-25 the printed iteration differences are 6.1e-5 to
          8.3e-5, while this sign changes the closed form by 7.5e-7 to 5.9e-6.

        :param m1: Mass of object 1
        :param m2: Mass of object 2
        :param chi1U: Dimensionless spin vector of object 1
        :param chi2U: Dimensionless spin vector of object 2
        :param S1U: Spin vector of object 1
        :param S2U: Spin vector of object 2
        :param r: Separation between object 1 and object 2
        """
        self.f_Htot_xyplane_binary(m1, m2, S1U, S2U, r)
        self.f_dr_dt(
            self.Htot_xyplane_binary, m1, m2, _N12_PLANE, chi1U, chi2U, S1U, S2U, r
        )
        self.p_r = _closed_form_p_r(m1, m2, chi1U, chi2U, r, self.dr_dt)


if __name__ == "__main__":
    import doctest
    import os
    import sys

    results = doctest.testmod()
    if results.failed > 0:
        print(f"Doctest failed: {results.failed} of {results.attempted} test(s)")
        sys.exit(1)
    else:
        print(f"Doctest passed: All {results.attempted} test(s) passed")

    in_m1, in_m2, in_r12 = sp.symbols("m1 m2 r12")
    in_chi1U: List[sp.Expr] = ixp.declarerank1("chi1U")
    in_chi2U: List[sp.Expr] = ixp.declarerank1("chi2U")
    in_S1U: List[sp.Expr] = ixp.declarerank1("S1U")
    in_S2U: List[sp.Expr] = ixp.declarerank1("S2U")
    for Alternative in [False, True]:
        p_r = PN_p_r(
            in_m1,
            in_m2,
            in_chi1U,
            in_chi2U,
            in_S1U,
            in_S2U,
            in_r12,
            use_alternative_approach_for_p_r=Alternative,
        )
        results_dict = ve.process_dictionary_of_expressions(
            p_r.__dict__, fixed_mpfs_for_free_symbols=True
        )
        ve.compare_or_generate_trusted_results(
            os.path.abspath(__file__),
            os.getcwd(),
            # File basename. If this is set to "trusted_module_test1", then
            #   trusted results_dict will be stored in tests/trusted_module_test1.py
            f"{os.path.splitext(os.path.basename(__file__))[0]}_Alternative{Alternative}",
            results_dict,
        )
