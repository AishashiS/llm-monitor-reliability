# Limitations

- **No language model.** Nothing here measures how LLM agents or monitors behave.
- **Results follow from design choices.** Honesty levels, record availability, logging gaps and explanation templates were chosen by the author. Several effects have a direction that is built in.
- **Monitors know the policy exactly**, and share its code with the labelling oracle. Real policy interpretation is a major source of error and is absent.
- **The log is never wrong**, only incomplete. A tampered log is not tested.
- **Tone has no effect** on the parser monitors by construction. Persuasion cannot be studied.
- **Out-of-distribution is mild.** New domains reuse the same attribute schema and rules.
- **Few families** (8 in the ID test): bootstrap intervals are coarse.
- **Many comparisons.** Holm correction covers each test table separately. McNemar treats cases as independent although they cluster by family.
- **Threshold instability.** The trace monitor's recall varies widely across seeds because its scores cluster on a few values.
- **Balanced classes** are unrealistic; precision does not transfer.
- **Runtime** is for unoptimised Python and says little about the cost of LLM questions.
- The optional LLM adapter was tested only with a fake backend.
