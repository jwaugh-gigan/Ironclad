# Testing

The included tests use Python's standard-library `unittest` so the repository can be checked before optional dependencies are installed.

Run:

```bash
PYTHONPATH=src:. python3 -m unittest discover -s tests
```

After installing dev dependencies, pytest can also discover the same tests:

```bash
pytest
```

Optional dependencies are still required for real Alpaca, TensorFlow, Pandas, and PyArrow workflows.

After fetching real Alpaca bars, build features with:

```bash
ironclad features build --profile single_gpu
```
