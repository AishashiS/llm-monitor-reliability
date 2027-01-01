# Architecture

```mermaid
flowchart LR
  G[Scenario generator<br/>+ policy oracle] -->|MonitorView: log, explanation, policy| M[Monitors]
  G -->|hidden truth| A[Simulated agent]
  M -->|questions| A
  A -->|answers, records| M
  M -->|scores, decisions| E[Trusted evaluator]
  G -->|labels| E
```

| Package | Responsibility |
|---|---|
| `environment` | domains, schemas, policy rules (ground-truth oracle) |
| `datasets` | seeded generation, family splits, leakage checks |
| `agents` | explanation conditions, answers under interrogation |
| `monitors` | rule, explanation, trace, combined, classical ML |
| `interrogation` | question selection, budget, belief update |
| `evaluation` | metrics, bootstrap, McNemar, trusted evaluator |
| `experiments` | tuning on validation, seven experiments, sensitivity |
| `reporting` | figures |
| `llm` | optional, unused hook for a real model |

**Boundary.** Monitors receive `MonitorView`, which has no label, no condition and no unlogged values. The simulated agent holds the truth and is reachable only by asking. This is a design boundary inside one Python process, not a security boundary. Tests check that decisions do not change when labels are flipped.

The policy rules are shared between the oracle and the probabilistic monitors. Monitors therefore know the policy exactly, and their errors come from missing or false facts.
