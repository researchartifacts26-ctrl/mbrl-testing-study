"""I/O helpers for the unchanged saved CartPole analysis reductions."""

import ast
import contextlib
import importlib
import io
from pathlib import Path
import sys
import types


@contextlib.contextmanager
def modules(source):
    names = [p.stem for p in Path(source).glob("*.py")]
    previous = {name: sys.modules.pop(name, None) for name in names}
    sys.path.insert(0, str(source))
    try:
        yield {name: importlib.import_module(name) for name in
               ("cartpole_adapter", "cartpole_native", "cartpole_faults", "cartpole_report",
                "final_review_matched_inspector")}
    finally:
        sys.path.remove(str(source))
        for name, value in previous.items():
            sys.modules.pop(name, None)
            if value is not None:
                sys.modules[name] = value


def body(module, name):
    return next(node.body for node in ast.parse(Path(module.__file__).read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def assigned(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id == name
                                               for target in node.targets for n in ast.walk(target))


def execute(module, statements, values=None, namespace=None, quiet=False):
    namespace = namespace if namespace is not None else {**vars(module), **(values or {})}
    statements = [node for node in statements if not isinstance(node, ast.Return)]
    code = compile(ast.Module(body=statements, type_ignores=[]), module.__file__, "exec")
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code, namespace)
    else:
        exec(code, namespace)
    return namespace


def with_reader(function, **bindings):
    result = types.FunctionType(function.__code__, {**function.__globals__, **bindings},
                                function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def common_suffix(module):
    statements = body(module, "run")
    loop = next(i for i, node in enumerate(statements) if isinstance(node, ast.For)
                and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "enumerate")
    return statements[loop + 1:]


def native_split(module):
    statements = body(module, "audit")
    index = next(i for i, node in enumerate(statements) if assigned(node, "reports"))
    return statements[:index], statements[index:]


def fault_split(module):
    statements = body(module, "audit")
    index = next(i for i, node in enumerate(statements) if assigned(node, "overlap_reps"))
    return statements[:index], statements[index:]


def inspector_blocks(module):
    statements = body(module, "main")
    tree = ast.Module(body=statements, type_ignores=[])
    selected = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name) and node.test.id == "is_common")
    start = next(i for i, node in enumerate(statements) if assigned(node, "overlap"))
    end = next(i for i, node in enumerate(statements) if assigned(node, "local_control_paths"))
    return selected.body, statements[start:end]


def panel_blocks(module):
    tree = ast.Module(body=body(module, "audit"), type_ignores=[])
    selected = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Compare) and isinstance(node.test.comparators[0], ast.Constant)
                    and node.test.comparators[0].value == "fault_validation")
    return selected.body, selected.orelse[0].body
