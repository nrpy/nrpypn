# Command Line and TwoPunctures

> Supply CLI inputs and interpret the printed TwoPunctures assignments. · Status: confirmed
> Up: [Usage](index.md)

## Summary

Run `python3 -m nrpypn.quasicirc` with the mass ratio, separation, and spin
components to print `P_t` and `P_r`. With missing inputs, the program instead
prints its orbital assumptions, TwoPunctures guidance, and argument help.
The mapping identifies object 1 with the plus puncture and object 2 with the
minus puncture. The program supplies text instructions, not a completed
TwoPunctures parameter file or a solver invocation.

## Detail

### Positional Inputs and Output

`quasicirc.main` defines float-valued positional arguments in the following
order. An equal-mass, separation-12, nonspinning request is shown below.

| Position | Argument | Meaning |
| --- | --- | --- |
| 1 | `qmassratio` | Mass ratio `m2/m1`, enforced `>= 1`. (Ev: `nrpypn/NRPyPN_shortcuts.py::_normalized_masses`) |
| 2 | `nr` | Total coordinate separation between the black holes. |
| 3, 4, 5 | `nchi1x`, `nchi1y`, `nchi1z` | Dimensionless spin components of object 1. |
| 6, 7, 8 | `nchi2x`, `nchi2y`, `nchi2z` | Dimensionless spin components of object 2. |

```bash
python3 -m nrpypn.quasicirc 1 12 0 0 0 0 0 0
```

Evidence (descriptive behavior): `nrpypn/quasicirc.py::main`; `nrpypn/NRPyPN_shortcuts.py::_normalized_masses`; corroboration: `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`.

With all positional inputs present, `main` calls
`eval__P_t__and__P_r` and prints the returned values using
`print(f"P_t: {pt}, P_r: {pr}")`. Before parsing, if neither `--`, `-h`, nor
`--help` is present and every dash-prefixed token parses as a `float` (such
as negative scientific-notation spins like `-1e-2`), `main` prepends `--` so
`argparse` accepts negative scientific notation without misclassifying unknown
flags. If `eval__P_t__and__P_r` raises `ValueError` for invalid domain inputs or a
violation of the local positivity checks (`M Omega > 0`, `dH_circ/dr > 0`,
`dE_GW/dt + dM/dt > 0`), `main` reports the message through `parser.error`.

Evidence (descriptive behavior): `nrpypn/quasicirc.py::main`; `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`; corroboration: `nrpypn/NRPyPN_shortcuts.py::_checked_spin`.

### Missing Inputs and Help

Each positional argument has `nargs="?"`. After parsing, if any argument is
`None`, `main` prints the orbital assumptions and TwoPunctures instructions,
then calls `parser.print_help()`. It does not evaluate momenta in that branch.
Thus both an invocation with no positional inputs and one with only some
inputs take the guidance branch. These are not implicit default physical
parameters. `--help` requests argparse's argument help; the extra
TwoPunctures guidance is written in the separate missing-input branch.

Evidence (descriptive behavior): `nrpypn/quasicirc.py::main`; corroboration: `README.md::Quick Install from the Command Line (Bash Shell)`.

### Orbital Geometry and Object Labels

The printed assumptions place object 1 on the positive x-axis and object 2
on the negative x-axis, with the center of mass at the origin and the
instantaneous orbit in the x–y plane. The implementation's Hamiltonian
substitutions use `n12U = (1, 0, 0)`, `n21U = (-1, 0, 0)`,
`p1U = (-Pr, Pt, 0)`, and `p2U = (Pr, -Pt, 0)`.

Evidence (descriptive behavior): `nrpypn/quasicirc.py::main`; `nrpypn/PN_p_r.py::_plane_hamiltonian`; corroboration: `nrpypn/NRPyPN_shortcuts.py`.

The no-input instructions associate the plus puncture with object 1 and
the minus puncture with object 2. With `q = qmassratio = m2/m1`, the
following assignments are printed. In particular, for `q > 1` the minus
target mass is larger. A plus label does not mean the larger mass.

| TwoPunctures parameter | Printed assignment |
| --- | --- |
| `TwoPunctures::give_bare_mass` | `no` |
| `TwoPunctures::target_m_minus` | `q/(1+q)` |
| `TwoPunctures::target_m_plus` | `1/(1+q)` |
| `TwoPunctures::par_P_plus[0]` | `-P_r` (Ev: `nrpypn/quasicirc.py::main`) |
| `TwoPunctures::par_P_plus[1]` | `+P_t` (Ev: `nrpypn/quasicirc.py::main`) |
| `TwoPunctures::par_P_minus[0]` | `+P_r` (Ev: `nrpypn/quasicirc.py::main`) |
| `TwoPunctures::par_P_minus[1]` | `-P_t` (Ev: `nrpypn/quasicirc.py::main`) |
| `TwoPunctures::par_S_plus[0]` | `nchi1x * target_m_plus**2` |
| `TwoPunctures::par_S_plus[1]` | `nchi1y * target_m_plus**2` |
| `TwoPunctures::par_S_plus[2]` | `nchi1z * target_m_plus**2` |

Evidence (descriptive behavior): `nrpypn/quasicirc.py::main`; corroboration: `nrpypn/PN_p_r.py::_circular_expressions`, `nrpypn/PN_p_r.py::_plane_hamiltonian`.

For the minus spin the program prints only “similarly for
`TwoPunctures::par_S_minus[]`.” Expanding that instruction using the
implemented object-2 spin substitution gives
`par_S_minus[i] = nchi2[i] * target_m_minus**2` for x, y, and z. Here
`nchi2[i]` means `nchi2x`, `nchi2y`, or `nchi2z`, respectively; this
componentwise expression is an expansion of the abbreviated guidance, not
an additional literal output line.

Evidence (descriptive behavior): `nrpypn/quasicirc.py::main`; `nrpypn/PN_p_r.py::_circular_expressions`.

### Limits of the Printed Mapping

The printed guidance preserves the signed momentum components `(-P_r, +P_t)`
and `(+P_r, -P_t)`, matching the canonical xy-plane orientation in
`_plane_hamiltonian` and the numerical-output branch.
Neither branch writes these assignments to a parameter file or transfers
them to a solver. The guidance does not print z-momentum assignments or
puncture position/separation parameters, although the Hamiltonian
substitutions set both z momenta to zero. The printed list therefore does
not specify a complete TwoPunctures configuration or establish behavior of
an installed TwoPunctures solver.

Evidence (descriptive behavior): `nrpypn/quasicirc.py::main`; `nrpypn/PN_p_r.py::_plane_hamiltonian`; corroboration: `README.md::Purpose`.

## Sources

- [quasicirc.py](../../nrpypn/quasicirc.py) — `main` positional arguments, missing-input messages, complete-input evaluator call and print, and the `__main__` block.
- [eval_p_t_and_p_r.py](../../nrpypn/eval_p_t_and_p_r.py) — `eval__P_t__and__P_r` input order and return statement.
- [NRPyPN_shortcuts.py](../../nrpypn/NRPyPN_shortcuts.py) — `_normalized_masses`, `_checked_spin`, and module-level derived-vector declarations.
- [PN_p_r.py](../../nrpypn/PN_p_r.py) — `_plane_hamiltonian` and `_circular_expressions`.
- [README.md](../../README.md) — `## Purpose` and `### Quick Install from the Command Line (Bash Shell)`.

## See Also

- Depends on: [Numerical Evaluation](numerical-evaluation.md)
- Depends on: [Installation and Packaging](../architecture/installation-and-packaging.md)
- Depends on: [Symbols and Conventions](../equations/symbols-and-conventions.md)
- See also: [Calculation Overview](../architecture/overview.md)
- See also: [Scientific Evidence](../validation/scientific-evidence.md)
