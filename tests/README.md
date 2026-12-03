# Tests

The tests check that every command example in the main `README.md` and a set
of direct Python calls still give the stored reference outputs in `data/`.
From the repository directory (Windows PowerShell shown; on Linux or macOS use
`.venv/bin/python`):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

They also run automatically on GitHub (Linux and Windows) for every pull
request. A failure means an output changed; read `generate_reference.py`
before regenerating the reference files.

## Portable backend

`test_portable.py` runs the exported models against the same frozen outputs.
The complete development installation also runs the portable-to-joblib
comparisons. From an environment containing the portable package and pytest,
run `python -m pytest /path/to/checkout/tests/test_portable.py` from outside
the checkout. Tests requiring a live joblib reference are skipped in that
environment.

The committed files under `models/portable/` were exported with NumPy 2.4.4,
scikit-learn 1.8.0 and ONNX 1.23.2. To reproduce the export, install the
reference requirements and `onnx==1.23.2` in a development environment,
then run `python tools/export_portable.py --output <output-directory>`.
Each JSON manifest records the SHA-256 digest of its reference bundle.
