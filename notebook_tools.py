"""Reuse selected definitions from the repository notebook without running its cells."""

import ast
import json
from pathlib import Path
import re


def load_definitions(project: Path, names: tuple[str, ...], namespace: dict) -> dict:
    notebook = project / "DSSE_Net_Nested_CV.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    pattern = re.compile(r"^(?:class|def) (" + "|".join(map(re.escape, names)) + r")\b", re.M)
    definitions = {}
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or not pattern.search(source):
            continue
        for node in ast.parse(source).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
                if node.name in definitions:
                    raise ValueError(f"Duplicate notebook definition: {node.name}")
                definitions[node.name] = node
    nodes = [definitions[name] for name in names]
    module = ast.Module(body=nodes, type_ignores=[])
    scope = dict(namespace)
    exec(compile(module, str(notebook), "exec"), scope)
    return {name: scope[name] for name in names}
