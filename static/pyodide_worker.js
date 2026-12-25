// Dedicated Web Worker for running Python DSA solutions in Pyodide (browser WASM sandbox).
const PYODIDE_INDEX = "https://cdn.jsdelivr.net/pyodide/v0.27.4/full/";

let pyodideReadyPromise = null;

async function ensurePyodide() {
  if (!pyodideReadyPromise) {
    pyodideReadyPromise = (async () => {
      importScripts(`${PYODIDE_INDEX}pyodide.js`);
      return await loadPyodide({ indexURL: PYODIDE_INDEX });
    })();
  }
  return await pyodideReadyPromise;
}

const HARNESS_PY = `
import copy
import inspect
import json
import math
import typing

def _run_dsa_suite(user_code, fn_name, cases_json):
    cases = json.loads(cases_json)
    ns = {
        "List": typing.List,
        "Dict": typing.Dict,
        "Tuple": typing.Tuple,
        "Set": typing.Set,
        "Optional": typing.Optional,
        "Any": typing.Any,
    }
    try:
        exec(user_code, ns)
    except Exception as exc:
        return json.dumps({
            "error": f"{type(exc).__name__}: {exc}",
            "passed": 0,
            "total": len(cases),
            "failures": [],
        })

    target = None
    if fn_name and fn_name in ns and callable(ns[fn_name]):
        target = ns[fn_name]
    elif "Solution" in ns and isinstance(ns["Solution"], type):
        inst = ns["Solution"]()
        if fn_name and hasattr(inst, fn_name):
            target = getattr(inst, fn_name)
        else:
            methods = [m for m in dir(inst) if not m.startswith("_") and callable(getattr(inst, m))]
            if methods:
                target = getattr(inst, methods[0])
    if target is None:
        user_fns = [
            v for k, v in ns.items()
            if not k.startswith("_") and callable(v) and getattr(v, "__module__", None) != "typing" and not isinstance(v, type)
        ]
        if user_fns:
            target = user_fns[-1]

    if target is None:
        return json.dumps({
            "error": f"No callable function found (expected '{fn_name or 'solution'}').",
            "passed": 0,
            "total": len(cases),
            "failures": [],
        })

    def _equal(a, b):
        if isinstance(a, float) or isinstance(b, float):
            try:
                return math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-5)
            except Exception:
                return False
        if isinstance(a, tuple) and isinstance(b, list):
            return list(a) == b
        if isinstance(a, list) and isinstance(b, tuple):
            return a == list(b)
        return a == b

    passed = 0
    failures = []
    for idx, case in enumerate(cases, 1):
        args = copy.deepcopy(case.get("args", []))
        expected = case.get("expected")
        label = case.get("input_label") or repr(args)
        try:
            actual = target(*args) if isinstance(args, list) else target(args)
            if actual is None and isinstance(args, list) and args and expected is not None:
                # Handle in-place mutation problems gracefully
                if _equal(args[0], expected):
                    actual = args[0]
            if _equal(actual, expected):
                passed += 1
            else:
                failures.append({
                    "index": idx,
                    "input": str(label),
                    "expected": json.dumps(expected),
                    "actual": json.dumps(actual, default=str),
                    "error": "",
                })
        except Exception as exc:
            failures.append({
                "index": idx,
                "input": str(label),
                "expected": json.dumps(expected),
                "actual": "",
                "error": f"{type(exc).__name__}: {exc}",
            })

    return json.dumps({
        "error": "",
        "passed": passed,
        "total": len(cases),
        "failures": failures,
    })
`;

self.onmessage = async (event) => {
  const { id, code, fnName, cases } = event.data || {};
  try {
    const pyodide = await ensurePyodide();
    pyodide.globals.set("_hr_user_code", String(code || ""));
    pyodide.globals.set("_hr_fn_name", String(fnName || ""));
    pyodide.globals.set("_hr_cases_json", JSON.stringify(cases || []));
    const resultJson = await pyodide.runPythonAsync(
      HARNESS_PY + "\n_run_dsa_suite(_hr_user_code, _hr_fn_name, _hr_cases_json)"
    );
    self.postMessage({ id, ok: true, result: JSON.parse(resultJson) });
  } catch (err) {
    self.postMessage({ id, ok: false, error: err?.message || "Python test runner failed." });
  }
};
