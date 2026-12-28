# Build and verify

Use a fresh virtual environment. From a clone, with the environment activated, run the following.

```bash
python -m pip install build twine
python -m build
python -m twine check --strict dist/scanlift-1.1.0.tar.gz dist/scanlift-1.1.0-py3-none-any.whl
python -m pip install dist/scanlift-1.1.0-py3-none-any.whl
python -m pip check
python -m unittest discover -s tests -v
python -m scanlift reproduce b3-check
python examples/compare.py
```

The src layout lets the suite exercise the installed package. The tests include an independent implementation of a paired bootstrap, calendar sensitivity, synthetic null checks, labelled-row failure cases and the saved product forecasts. Simulated null checks are regression tests for specified distributions. They do not prove general validity.

For a fresh refit see [the replication protocol](replication.md). Keep generated reports and the OSF input out of commits. Preserve the byte representation of reference files. If floating point output varies, compare the numeric diagnostics before changing a tolerance.

## Release procedure

Run the test matrix and inspect the built wheel and source distribution. Confirm the version in pyproject.toml and scanlift.__version__. Create a matching v-prefixed tag on the reviewed commit. The manual Publish to PyPI workflow requires a tag and reruns the tests before the build. Its isolated publishing job uses [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) with GitHub owner Rafiffi, repository scanlift, workflow publish.yml and environment pypi. Keep credentials out of the repository.

## Compatibility

The historical B3 API and `python -m scanlift.run` remain available. Use `python -m scanlift reproduce` for the self-contained analysis. New applications should import `compare_predictions` or `compare_losses` from the package root. Loss field names in their reports reflect a general forecasting problem rather than the study's variable names.
