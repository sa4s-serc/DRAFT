# Human Evaluation Rubrics

Each generated output is rated on two criteria, **Closeness to Ground Truth** and **Architectural Correctness**, on a 1–5 scale.

## Task 1: Context → Decision (CD)

**Closeness to Ground Truth**: agreement with the documented decision, both in content and in how it reads. How closely the output resembles the ground truth matters here.

| Score | Description |
|:---:|---|
| 1 | Hallucinated, irrelevant, incoherent, or incomplete |
| 2 | Same topic, but a different or contradicting decision; key elements missing |
| 3 | Same core decision; key rationale or details missing or different |
| 4 | Same decision and most key details; similar verbosity and language, with minor differences |
| 5 | Equivalent to the documented decision in substance, verbosity and language |

**Architectural Correctness**: soundness of the output for the given input. Rate the architectural information, not formatting, verbosity, or stylistic polish.

| Score | Description |
|:---:|---|
| 1 | Hallucinated, irrelevant, incoherent, or incomplete |
| 2 | Major flaws: unsound choice, or contradicts the input |
| 3 | Plausible, but weakly justified or contains notable errors or unsupported details |
| 4 | Sound and fits the input; minor inaccuracies or omissions |
| 5 | Sound, well justified and free of errors, or equal to the documented decision |

## Task 2: Title → Body (TB)

**Closeness to Ground Truth**: agreement with the documented ADR, both in content and in how it reads. How closely the output resembles the ground truth matters here.

| Score | Description |
|:---:|---|
| 1 | Hallucinated, irrelevant, incoherent, or incomplete |
| 2 | Same topic and the same components as the documented ADR, but a different or contradicting decision; or missing key components |
| 3 | Same core decision; context, rationale or consequences largely missing or different |
| 4 | Same decision with most of the context, rationale and consequences; similar structure, verbosity and language, with minor differences |
| 5 | Equivalent to the documented ADR in substance, structure, verbosity and language |

**Architectural Correctness**: soundness of the ADR for the given title. Rate the architectural information, not formatting, verbosity, or stylistic polish. 

| Score | Description |
|:---:|---|
| 1 | Hallucinated, irrelevant, incoherent, or incomplete |
| 2 | Looks like an ADR with all the important components, but has major flaws: unsound decision, contradicts the title, or sections inconsistent with each other |
| 3 | Plausible, but weakly justified, or contains notable errors or unsupported details |
| 4 | Sound and fits the title; context, decision and consequences consistent; minor inaccuracies or omissions |
| 5 | Sound, well justified, internally consistent and free of errors, or equal to the documented ADR |


