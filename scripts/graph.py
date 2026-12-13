"""Builds the class graph of the project and writes it to src/srv/static/graph.json for the Graph view of the UI.

Run it from anywhere after changing the code: python scripts/graph.py
It only reads the source with ast and never imports the project, so it needs nothing but the standard library.
Every class under src becomes a node and the edges are found in the code itself:
    inherits: from a base class to the class that extends it
    uses: from a class to every class that keeps, creates, calls or names it in its body"""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
OUTPUT = SOURCE / "srv" / "static" / "graph.json"


def module_of(path: Path) -> str:
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def family_of(module: str) -> str:
    parts = module.split(".")
    return parts[2] if parts[1] == "llm" else parts[1]


def base_of(expression: ast.expr) -> ast.expr:
    return expression.value if isinstance(expression, ast.Subscript) else expression


def where_of(path: list[ast.AST], outside: str) -> str:
    functions = [node.name for node in path if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return functions[-1] if functions else outside


def collect(tree: ast.Module, module: str) -> dict[str, ast.ClassDef]:
    return {f"{module}.{node.name}": node for node in tree.body if isinstance(node, ast.ClassDef)}


def scope_of(tree: ast.Module, module: str, classes: dict[str, ast.ClassDef]) -> dict[str, str]:
    scope = {node.name: f"{module}.{node.name}" for node in tree.body if isinstance(node, ast.ClassDef)}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
            for alias in node.names:
                if f"{node.module}.{alias.name}" in classes:
                    scope[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return scope


def references(node: ast.AST, scope: dict[str, str], outside: str, path: list[ast.AST] = list()):
    if isinstance(node, ast.Name) and node.id in scope:
        yield scope[node.id], where_of(path, outside)
    elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in scope:
        yield scope[node.value], where_of(path, outside)
    for child in ast.iter_child_nodes(node):
        yield from references(child, scope, outside, path + [node])


def describe(node: ast.ClassDef) -> dict:
    fields, methods = list(), list()
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            fields.append(item.target.id)
        elif isinstance(item, ast.Assign):
            fields.extend(target.id for target in item.targets if isinstance(target, ast.Name))
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            abstract = any(ast.unparse(decorator).endswith("abstractmethod") for decorator in item.decorator_list)
            methods.append({"name": item.name, "line": item.lineno, "abstract": abstract})
    return {"fields": fields, "methods": methods}


def build() -> dict:
    trees = {module_of(path): ast.parse(path.read_text(), str(path)) for path in sorted(SOURCE.rglob("*.py"))}
    classes = {name: node for module, tree in trees.items() for name, node in collect(tree, module).items()}
    nodes, edges, parents = dict(), list(), dict()
    for module, tree in trees.items():
        scope = scope_of(tree, module, classes)
        for name, node in collect(tree, module).items():
            bases, external = list(), list()
            for base in node.bases:
                target = base_of(base)
                if isinstance(target, ast.Name) and target.id in scope:
                    bases.append(scope[target.id])
                else:
                    external.append(ast.unparse(target))
            parents[name] = bases
            edges.extend({"source": base, "target": name, "type": "inherits"} for base in bases)
            uses = dict()
            found = [
                *[pair for base in node.bases if isinstance(base, ast.Subscript) for pair in references(base.slice, scope, "type arguments")],
                *[pair for item in [*node.keywords, *node.body] for pair in references(item, scope, "fields")]
            ]
            for used, where in found:
                if used != name:
                    uses.setdefault(used, list())
                    if where not in uses[used]:
                        uses[used].append(where)
            edges.extend({"source": used, "target": name, "type": "uses", "where": where} for used, where in uses.items())
            nodes[name] = {
                "id": name,
                "name": node.name,
                "family": family_of(module),
                "module": module,
                "file": str(Path(*module.split(".")).with_suffix(".py")),
                "line": node.lineno,
                "doc": ast.get_docstring(node) or "",
                "external_bases": external,
                **describe(node)
            }
    for name, node in nodes.items():
        node["kind"] = kind_of(name, nodes, parents)
    return {
        "nodes": sorted(nodes.values(), key = lambda node: node["id"]),
        "edges": sorted(edges, key = lambda edge: (edge["type"], edge["source"], edge["target"]))
    }


def kind_of(name: str, nodes: dict, parents: dict) -> str:
    lineage, queue = list(), [name]
    while queue:
        current = queue.pop()
        lineage.append(current)
        queue.extend(parents[current])
    external = {base for current in lineage for base in nodes[current]["external_bases"]}
    if any(base.endswith("Enum") for base in external):
        return "enum"
    if "ABC" in nodes[name]["external_bases"] or any(method["abstract"] for method in nodes[name]["methods"]):
        return "abstract"
    if "BaseModel" in external:
        return "model"
    return "class"


if __name__ == "__main__":
    graph = build()
    OUTPUT.write_text(json.dumps(graph, indent = 2, ensure_ascii = False) + "\n")
    kinds = {kind: sum(edge["type"] == kind for edge in graph["edges"]) for kind in ("inherits", "uses")}
    print(f"{len(graph['nodes'])} classes, {kinds['inherits']} inherits and {kinds['uses']} uses edges -> {OUTPUT.relative_to(ROOT)}")
