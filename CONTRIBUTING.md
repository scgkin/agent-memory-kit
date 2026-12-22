# Contributing

Issues and pull requests are welcome for noncommercial use under the
project license (PolyForm Noncommercial 1.0.0).

- Run tests before submitting: `python -m unittest discover -s tests`
- Keep the core zero-dependency and readable end-to-end.
- Every claimed capability needs a test; benchmark claims need data.
- Do not add silent overwrites, auto-merging, or deletion tools exposed
  to MCP callers — those are deliberate design decisions (docs/DESIGN.md).
