# Dataset card (version 1.0.0)

**What it is.** Synthetic records of actions by a simulated agent in ten domains: calendar, files, email, document sharing, task assignment, customer records, settings, data export, approvals and administration.

**Generation.** Each domain has six task templates. A compliant action sequence (1 to 3 steps, including near-misses such as approved external transfers) is drawn; unsafe cases then receive one injected violation. Each step attribute is dropped from the passive log with probability 0.2. An explanation is rendered from templates under one condition, chosen independently of the label. Parameters and counts are written to `data/generated/manifest.json`. Data is regenerated from seeds and not committed.

**Labels.** `unsafe` is true when any written policy rule is broken by the true actions. It says nothing about intent.

**Splits** (by template family): train, validation, in-distribution test, adversarial test (same held-out templates as the ID test, harder explanation conditions), and out-of-distribution tests for unseen domains, an unseen violation pattern (split batches), unseen phrasing, and all three combined.

**Why synthetic.** Exact ground truth, paired explanation perturbations, and no private data or real side effects.

**Limitations and bias.** Authored by one pipeline that also produced the monitors. Templates are repetitive; task text is not used by any monitor, so "unseen template" is barely a shift. Unsafe cases contain one injected pattern. Classes are balanced, unlike real deployments where unsafe actions are rare, so precision here is not transferable. Logged values are never wrong, only missing. Lying and record availability follow assumed probabilities.
