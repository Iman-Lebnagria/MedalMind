"""Writes requirements.txt (what the app needs) and requirements-dev.txt (extras for tests/scripts)
from the packages the code REALLY imports, pinned to the versions installed right now.

Run it inside the CLEAN virtual environment where the app and the tests already work:

    python scripts/make_requirements.py
"""
import ast
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ["app.py", "src"]            # needed to run the app on the Space
DEV = ["tests", "scripts"]             # only needed to develop / test
SKIP_DIRS = {".venv", "venv", "wandb", "__pycache__", ".git", "node_modules"}


def imported_modules(targets):
    found = set()
    for target in targets:
        path = ROOT / target
        files = [path] if path.is_file() else sorted(path.rglob("*.py")) if path.exists() else []
        for file in files:
            if SKIP_DIRS & set(file.parts):
                continue
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    found.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    found.add(node.module.split(".")[0])
    return found


def pinned(modules, local):
    """module names -> sorted 'package==version' lines (stdlib and the project's own modules are skipped)."""
    owners, lines, problems = metadata.packages_distributions(), set(), []
    for module in sorted(modules):
        if module in sys.stdlib_module_names or module in local:
            continue
        dists = owners.get(module)
        if not dists:
            problems.append(module)
            continue
        lines.add(f"{dists[0]}=={metadata.version(dists[0])}")
    return sorted(lines, key=str.lower), problems


def main():
    # the project's own modules: .py files in the root and real packages (folders with __init__.py).
    # Folders like wandb/ (run logs) must NOT count, or the wandb package would be skipped.
    local = {p.stem for p in ROOT.glob("*.py")} | {
        p.name for p in ROOT.iterdir()
        if p.is_dir() and (p / "__init__.py").exists() and p.name not in SKIP_DIRS}
    runtime, bad1 = pinned(imported_modules(RUNTIME), local)
    dev, bad2 = pinned(imported_modules(DEV), local)
    dev = [line for line in dev if line not in runtime]

    (ROOT / "requirements.txt").write_text("\n".join(runtime) + "\n")
    (ROOT / "requirements-dev.txt").write_text("-r requirements.txt\n" + "\n".join(dev) + "\n")
    print(f"Python {sys.version.split()[0]}\n\nrequirements.txt\n  " + "\n  ".join(runtime))
    print("\nrequirements-dev.txt (adds)\n  " + "\n  ".join(dev))
    if bad1 + bad2:
        print("\nIMPORTED BUT NOT INSTALLED (install them, then rerun):", sorted(set(bad1 + bad2)))


if __name__ == "__main__":
    main()
