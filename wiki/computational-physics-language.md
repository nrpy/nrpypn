# Language For Computational Physicists

> Translate vague software-management wording into the direct language used by computational physicists. · Status: confirmed
> Up: [NRPyPN Knowledge Base](../AGENTS.md)

## Summary

Write prose by naming the equation, quantity, operation, numerical method, file,
or result under discussion. This rule applies to every explanation read by a
person or an agent: KB pages, other documentation, comments, docstrings,
command-line help, diagnostics, and text emitted by generators. Begin with the
problem statement, identify inputs and outputs, state mathematical and numerical
assumptions, and describe exactly which expressions are constructed or evaluated.

## Detail

### Start From The Computation

Before writing a sentence, identify its concrete subject. Prefer the established
NRPyPN vocabulary: symbolic expression, scalar, tensor, indexed expression,
mass ratio, separation, canonical momentum, spin component, PN order,
Hamiltonian derivative, orbital frequency, flux, initial data, source file,
command-line input, exact coefficient, and regression comparison.

Describe the operation directly. State what is differentiated, contracted,
substituted, registered, generated, compiled, evolved, compared, or written. When
it matters, give the tensor indices, coordinate basis, units, numerical order,
inputs, outputs, and failure condition. A reader should not have to decode a
project-management metaphor to discover the computation.

### Translation Table

Translations depend on meaning; choose the most specific entry that is true.

| Avoid in explanatory prose | Prefer |
| --- | --- |
| artifact | generated file, output file, executable, plot, data table, test result, build output, or named source file |
| contract | required behavior, interface definition, mathematical assumption, numerical requirement, or expected result |
| schema | file format, data layout, field definitions, parameter list, table columns, or page layout |
| surface | public functions, command-line options, configuration parameters, or host interface |
| payload | values, input data, output data, message fields, or array contents |
| plumbing | call sequence, data path, registration path, build steps, or input/output path |
| pipeline | ordered calculation stages, sequence of kernels, or named numerical method |
| bridge | host-transfer array, conversion function, coupling term, or named interface |
| bundle | photon chunk, component array, group of fields, or another named collection |
| gate | required check, acceptance condition, comparison, or test |
| harness | test program, test driver, comparison script, or generated example |
| fixture | test input, reference data, initial data, or expected output |
| consumer | calling function, generated solver, host code, reader, or downstream calculation |
| owner | defining module, generating function, equation module, or responsible test |
| lifecycle | generation, initialization, evolution, output, and cleanup steps, naming only the steps that apply |

Do not replace one vague noun with another. For example, “the generation
artifact satisfies the schema contract” should become a checkable statement such
as “the generated TOML file contains every runtime parameter used by
`rhs_eval_block`.”

### Exact And Mathematical Names

Preserve exact identifiers and established scientific language. “Contract the
upper index with the first lower index” is correct tensor language. Physical
surfaces and normal bundles retain their mathematical names. A named algorithm
such as Split-Pipeline also retains its name. Memory ownership, POSIX file
ownership, and distributed subdomain ownership are precise when the sentence
states which memory, file, or subdomain is owned. Likewise,
`schema.json`, `actions/upload-artifact`, a quoted upstream heading, or a public
API name must retain its exact spelling. Format exact names as code or quote them,
then explain their role with the vocabulary above. Outside exact names and direct
quotations, reserve “artifact” for its archaeological meaning.

### Required Review And Conciseness

For every new or substantially revised passage read by people or agents:

1. Replace left-column software metaphors (including inflections such as
   `owning`, `owned`, `owns`, and `ownership`) with the concrete mathematical,
   numerical, or file-level subject or operation.
2. Eliminate prose paragraphs that restate adjacent Markdown table cells; put
   per-row evidence directly in table cells with compact
   ``(Ev: `module.py::symbol`)`` tags when needed.
3. Omit repeated generic regression-scope disclaimers already covered by
   [KB Rules](SCHEMA.md#volatile-information-policy); state only module-specific
   gaps such as NaN acceptance or trusted-file generation.
4. Compare recurring terminology with the [Glossary](glossary.md) and review
   meaning rather than performing blind global word replacements.

Older prose outside the changed paragraph or section may be translated in a
focused follow-up; newly written vague wording is not permitted.

Evidence (normative rule): `AGENTS.md::Human-Facing Language`.

## Sources

- [AGENTS.md](../AGENTS.md) - `## Human-Facing Language`

## See Also

- Depends on: [Glossary](glossary.md)
- See also: [KB Rules](SCHEMA.md)
- Validated by: [Workflows](workflows.md#deterministic-and-review-checks)
