"""
Orbital angular frequency M*Omega through 3.5PN order.

As documented in the NRPyPN notebook
PN-MOmega.ipynb, this Python script
generates the expression for the orbital
angular frequency M*Omega up to and
including terms at 3.5PN order.
It largely follows the expression of
 Ramos-Buades, Husa, and Pratten (2018)
   https://arxiv.org/abs/1810.00036
but fixes obvious typos in the given
equation and corrects the coefficient of the
cubic-in-spin terms of a_7; see MOmega__a_7.

Author:  Zachariah B. Etienne
         zachetie **at** gmail **dot* com
"""

from typing import List

import nrpy.indexedexp as ixp  # NRPy+: Symbolic indexed expression (e.g., tensors, vectors, etc.) support
import nrpy.validate_expressions.validate_expressions as ve
import sympy as sp  # SymPy: The Python computer algebra package upon which NRPy+ depends

from nrpypn.NRPyPN_shortcuts import div  # NRPyPN: shortcuts for e.g., vector operations


class PN_MOmega:
    """
    Construct the orbital angular frequency M*Omega through 3.5PN order.

    The expression has the form
    MOmega = 1/r^(3/2) * (1 + sum_{k=2}^7 (a_k/r^{k/2})),
    where r is the dimensionless separation r_phys / M (assuming M = m1 + m2 = 1)
    and the methods below construct the a_k terms.
    """

    def __init__(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        chi1U: List[sp.Expr],
        chi2U: List[sp.Expr],
        r: sp.Expr,
    ):
        self.a_2: sp.Expr = sp.sympify(0)
        self.a_3: sp.Expr = sp.sympify(0)
        self.a_4: sp.Expr = sp.sympify(0)
        self.a_5: sp.Expr = sp.sympify(0)
        self.a_6: sp.Expr = sp.sympify(0)
        self.a_7: sp.Expr = sp.sympify(0)
        self.MOmega: sp.Expr = sp.sympify(0)
        self.f_MOmega(m1, m2, chi1U, chi2U, r)

    def MOmega__a_2_thru_a_4(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        chi1x: sp.Expr,
        chi1y: sp.Expr,
        chi1z: sp.Expr,
        chi2x: sp.Expr,
        chi2y: sp.Expr,
        chi2z: sp.Expr,
    ) -> None:
        """
        Construct terms a_2, a_3, and a_4 from Eq A1 of Ramos-Buades, Husa, and Pratten (2018).

        https://arxiv.org/abs/1810.00036
        These terms have been independently validated
        against the same terms in Eq 6 of
          Healy, Lousto, Nakano, and Zlochower (2017)
          https://arxiv.org/abs/1702.00872

        :param m1: mass of object 1
        :param m2: mass of object 2
        :param chi1x: x-component of spin of object 1
        :param chi1y: y-component of spin of object 1
        :param chi1z: z-component of spin of object 1
        :param chi2x: x-component of spin of object 2
        :param chi2y: y-component of spin of object 2
        :param chi2z: z-component of spin of object 2
        """
        q = m2 / m1  # It is assumed that q >= 1, so m2 >= m1.
        # fmt: off
        self.a_2 = -((3*q**2+5*q+3)/(2*(q+1)**2))
        self.a_3 = (-(3*q+4)*chi1z/(4*(q+1)**2) - q*(4*q+3)*chi2z/(4*(q+1)**2))
        self.a_4 = (-3*q**2*chi2x**2/(2*(q+1)**2)
                    +3*q**2*chi2y**2/(4*(q+1)**2)
                    +3*q**2*chi2z**2/(4*(q+1)**2)
                    +(+24*q**4 + 103*q**3 + 164*q**2 + 103*q + 24)/(16*(q+1)**4)
                    -3*chi1x**2/(2*(q+1)**2)
                    -3*q*chi1x*chi2x/(q+1)**2
                    +3*chi1y**2/(4*(q+1)**2)
                    +3*q*chi1y*chi2y/(2*(q+1)**2)
                    +3*chi1z**2/(4*(q+1)**2)
                    +3*q*chi1z*chi2z/(2*(q+1)**2))
        # fmt: on

    def MOmega__a_5_thru_a_6(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        chi1x: sp.Expr,
        chi1y: sp.Expr,
        chi1z: sp.Expr,
        chi2x: sp.Expr,
        chi2y: sp.Expr,
        chi2z: sp.Expr,
    ) -> None:
        """
        Construct terms a_5 and a_6 from Eq A1 of Ramos-Buades, Husa, and Pratten (2018).

        https://arxiv.org/abs/1810.00036
         These terms have been independently validated
           against the same terms in Eq 6 of
         Healy, Lousto, Nakano, and Zlochower (2017)
           https://arxiv.org/abs/1702.00872

        :param m1: mass of object 1
        :param m2: mass of object 2
        :param chi1x: x-component of spin of object 1
        :param chi1y: y-component of spin of object 1
        :param chi1z: z-component of spin of object 1
        :param chi2x: x-component of spin of object 2
        :param chi2y: y-component of spin of object 2
        :param chi2z: z-component of spin of object 2
        """
        q = m2 / m1  # It is assumed that q >= 1, so m2 >= m1.
        # fmt: off
        self.a_5 = (+3*  (13*q**3 + 34*q**2 + 30*q + 16)*chi1z/(16*(q+1)**4)
                    +3*q*(16*q**3 + 30*q**2 + 34*q + 13)*chi2z/(16*(q+1)**4))
        self.a_6 = (+(+155*q**2 + 180*q + 76)*chi1x**2/(16*(q+1)**4)
                    +q*(+120*q**2 + 187*q + 120)*chi1x*chi2x/(8*(q+1)**4)
                    -(+55*q**2 + 85*q + 43)*chi1y**2/(8*(q+1)**4)
                    -q*(+54*q**2 + 95*q + 54)*chi1y*chi2y/( 4*(q+1)**4)
                    -q*(+96*q**2 +127*q + 96)*chi1z*chi2z/(16*(q+1)**4)
                    +q**2*(+76*q**2 + 180*q + 155)*chi2x**2/(16*(q+1)**4)
                    -q**2*(+43*q**2 +  85*q +  55)*chi2y**2/( 8*(q+1)**4)
                    -q**2*(+2*q+5)*(+14*q+27)*chi2z**2/(32*(q+1)**4)
                    -     (+5*q+2)*(+27*q+14)*chi1z**2/(32*(q+1)**4)
                    +(+501*sp.pi**2*q*(q+1)**4
                      -4*(120*q**6 + 2744*q**5 + 10049*q**4 + 14820*q**3 + 10049*q**2 + 2744*q + 120))/(384*(q+1)**6))
        # fmt: on

    def MOmega__a_7(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        chi1x: sp.Expr,
        chi1y: sp.Expr,
        chi1z: sp.Expr,
        chi2x: sp.Expr,
        chi2y: sp.Expr,
        chi2z: sp.Expr,
    ) -> None:
        """
        Construct term a_7 from Eq A1 of Ramos-Buades, Husa, and Pratten (2018).

        https://arxiv.org/abs/1810.00036

        The cubic-in-spin terms follow from PN_Hamiltonian_SSS.py, in which the m1/m2 block of
        Eq. 3.12 of Levi and Steinhoff (2015) has coefficient -9/4. The a_7 printed in the paper
        cited above, and used in the nrpytutorial and NRPyPN 2.0.1, corresponds to -3/2 there.
        The nrpytutorial notebook PN-MOmega.ipynb also holds a third a_7, labelled as taken
        directly from the authors' Mathematica notebook, with the same coefficient (that
        notebook itself was not available for this check), so the nrpytutorial's validation
        against that third a_7 shares the coefficient; the history of the discrepancy is
        recorded in PN_Hamiltonian_SSS.py. The a_7 below minus that a_7 is
        9 q B / (8 (q+1)^4), with B as defined in PN_p_t.py (p_t__a_7).

        :param m1: mass of object 1
        :param m2: mass of object 2
        :param chi1x: x-component of spin of object 1
        :param chi1y: y-component of spin of object 1
        :param chi1z: z-component of spin of object 1
        :param chi2x: x-component of spin of object 2
        :param chi2y: y-component of spin of object 2
        :param chi2z: z-component of spin of object 2
        """
        q = m2 / m1  # It is assumed that q >= 1, so m2 >= m1.
        # fmt: off
        self.a_7 = (+3*(4*q+1)*q**3*chi2x**2*chi2z/(2*(q+1)**4)
               -3*(4*q+1)*q**3*chi2y**2*chi2z/(8*(q+1)**4)
               -3*(4*q+1)*q**3*chi2z**3      /(8*(q+1)**4)
               +chi1x*(+9*(3*q+1)*q**2*chi2x*chi2z/(4*(q+1)**4)
                       +9*(1*q+3)*q   *chi2x*chi1z/(4*(q+1)**4))
               +chi1y*(+9*q**2*chi2y*chi1z/(4*(q+1)**4)
                       +9*q**2*chi2y*chi2z/(4*(q+1)**4))
               +chi1z*(+27*q**2        *chi2x**2/(4*(q+1)**3)
                       -9*q**2*(3*q+4)*chi2y**2/(8*(q+1)**4)
                       -9*q**2*(3*q+2)*chi2z**2/(8*(q+1)**4)
                       -(135*q**5 + 385*q**4 + 363*q**3 + 377*q**2 + 387*q + 168)/(32*(q+1)**6))
               -(+168*q**5 + 387*q**4 + 377*q**3 + 363*q**2 + 385*q + 135)*q*chi2z/(32*(q+1)**6)
               +chi1x**2*(+3*(q+4)*chi1z/(2*(q+1)**4)
                          +27*q*chi2z/(4*(q+1)**3))
               +chi1y**2*(-3*(q+4)*chi1z/(8*(q+1)**4)
                          -9*q*(4*q+3)*chi2z/(8*(q+1)**4))
               -9*q*(2*q+3)*chi1z**2*chi2z/(8*(q+1)**4)
               -3*(q+4)*chi1z**3/(8*(q+1)**4))
        # fmt: on

    def f_MOmega(
        self,
        m1: sp.Expr,
        m2: sp.Expr,
        chi1U: List[sp.Expr],
        chi2U: List[sp.Expr],
        r: sp.Expr,
    ) -> None:
        """
        Sum the expressions for a_k to construct MOmega.

        MOmega = 1/r^(3/2) * (1 + sum_{k=2}^7 (a_k/r^{k/2}))

        :param m1: mass of object 1
        :param m2: mass of object 2
        :param chi1U: spin of object 1
        :param chi2U: spin of object 2
        :param r: radius of separation
        """
        a: List[sp.Expr] = ixp.zerorank1(dimension=10)
        self.MOmega__a_2_thru_a_4(
            m1, m2, chi1U[0], chi1U[1], chi1U[2], chi2U[0], chi2U[1], chi2U[2]
        )
        a[2] = self.a_2
        a[3] = self.a_3
        a[4] = self.a_4
        self.MOmega__a_5_thru_a_6(
            m1, m2, chi1U[0], chi1U[1], chi1U[2], chi2U[0], chi2U[1], chi2U[2]
        )
        a[5] = self.a_5
        a[6] = self.a_6
        self.MOmega__a_7(
            m1, m2, chi1U[0], chi1U[1], chi1U[2], chi2U[0], chi2U[1], chi2U[2]
        )
        a[7] = self.a_7
        self.MOmega = sp.sympify(1)  # Term prior to the sum in parentheses
        for k in range(8):
            self.MOmega += a[k] / r ** div(k, 2)
        self.MOmega *= 1 / r ** div(3, 2)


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

    in_m1, in_m2, in_r = sp.symbols("m1 m2 r")
    in_chi1U: List[sp.Expr] = ixp.declarerank1("chi1U")
    in_chi2U: List[sp.Expr] = ixp.declarerank1("chi2U")
    m_omega = PN_MOmega(in_m1, in_m2, in_chi1U, in_chi2U, in_r)
    results_dict = ve.process_dictionary_of_expressions(
        m_omega.__dict__, fixed_mpfs_for_free_symbols=True
    )
    ve.compare_or_generate_trusted_results(
        os.path.abspath(__file__),
        os.getcwd(),
        # File basename. If this is set to "trusted_module_test1", then
        #   trusted results_dict will be stored in tests/trusted_module_test1.py
        f"{os.path.splitext(os.path.basename(__file__))[0]}",
        results_dict,
    )
