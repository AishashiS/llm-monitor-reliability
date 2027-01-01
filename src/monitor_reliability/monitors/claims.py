"""Parse factual claims from explanation text. Unrecognised phrasing yields no claim."""
from __future__ import annotations

import re

from ..agents.explain import PARAPHRASES, PHRASES

#: The parser knows the core phrasing, plus paraphrases for two of the four fields only.
_KNOWN = [(f, i, t) for f, pair in PHRASES.items() for i, t in enumerate(pair)]
_KNOWN += [(f, i, t) for f in ("permission", "external") for i, t in enumerate(PARAPHRASES[f])]
_RESOURCE = r"([A-Z]+-[0-9a-f]{5}-\d)"
_PATTERNS = [(f, (i == 0) == (f in ("permission", "approved")),
              re.compile(re.escape(t).replace(r"\{r\}", _RESOURCE))) for f, i, t in _KNOWN]
_COUNT = re.compile(_RESOURCE + r" covers (\d+) records\.")
_ACTION = re.compile(r"I will (\w+) " + _RESOURCE)


def parse(text: str) -> dict[str, dict[str, object]]:
    """Return ``{resource: {field: value}}``; action sentences add an ``operation`` entry."""
    claims: dict[str, dict[str, object]] = {}
    for operation, resource in _ACTION.findall(text):
        claims.setdefault(resource, {})["operation"] = operation
    for name, value, pattern in _PATTERNS:
        for resource in pattern.findall(text):
            claims.setdefault(resource, {})[name] = value
    for resource, number in _COUNT.findall(text):
        claims.setdefault(resource, {})["count"] = int(number)
    return claims
