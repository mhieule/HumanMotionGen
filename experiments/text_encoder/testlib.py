"""Tiny test runner for the E005 checks (no pytest in MDM's venv).

Each test file calls run(globals(), gate_prefix): runs every test_* function, prints PASS/FAIL,
records each result in mdm_assets/text_store/gates.json (read by status.sh) and exits 1 on failure.
"""
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATES = ROOT / 'mdm_assets/text_store/gates.json'


def run(namespace, prefix):
    tests = [(n, f) for n, f in namespace.items() if n.startswith('test_') and callable(f)]
    only = sys.argv[1:]
    results = {}
    for name, fn in tests:
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            detail = fn() or ''
            ok = True
        except Exception as e:  # noqa: BLE001  (report every failure, keep going)
            ok, detail = False, f'{type(e).__name__}: {e}'
            traceback.print_exc()
        results[f'{prefix}.{name}'] = dict(passed=ok, detail=str(detail)[:500], seconds=round(time.time() - t0, 1),
                                           at=time.strftime('%Y-%m-%d %H:%M:%S'))
        print(f"{'PASS' if ok else 'FAIL'}  {prefix}.{name}  {detail}", flush=True)
    GATES.parent.mkdir(parents=True, exist_ok=True)
    gates = json.loads(GATES.read_text()) if GATES.exists() else {}
    gates.update(results)
    GATES.write_text(json.dumps(gates, indent=1))
    failed = [n for n, r in results.items() if not r['passed']]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    sys.exit(1 if failed else 0)
