# Contributing

## Principles

Changes must preserve mathematical honesty, deterministic tests, and explicit numerical limits. Claims about metrics, geodesics, curvature, or convergence need a derivation or a primary-source citation.

## Local workflow

1. Create an isolated environment.
2. Install the project with its test extra:

   ```bash
   python -m pip install -e '.[test]'
   ```

3. Run the suite:

   ```bash
   python -m pytest -q
   ```

4. Build a wheel and source archive in a clean tree.
5. Install the wheel into a fresh environment and run an import smoke test.

## Change requirements

- Validate array shape, dimension, finiteness, symmetry, and positive-definiteness at public boundaries.
- Add adversarial tests for invalid data and mathematical edge cases.
- Distinguish exact values from numerical approximations in names, docstrings, and results.
- Do not weaken tests to make a defect pass.
- Keep runtime dependencies minimal.
- Never commit credentials, private data, generated environments, or build artifacts.

## Pull requests

Describe the mathematical contract, compatibility impact, tests run, and any remaining approximation limits. A passing test suite is necessary but does not by itself validate a new mathematical claim.
