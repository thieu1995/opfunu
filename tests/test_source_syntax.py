from pathlib import Path
import warnings

import opfunu


def test_package_compiles_without_syntax_warnings():
    package_dir = Path(opfunu.__file__).parent
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        warnings.filterwarnings("error", message="invalid escape sequence", category=DeprecationWarning)
        for path in package_dir.rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
