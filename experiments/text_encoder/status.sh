#!/usr/bin/env bash
# E005 at a glance (any time, from anywhere in the repo):  experiments/text_encoder/status.sh
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mdm=$root/baselines/mdm
run=$mdm/save/E005_qwen4b_text
py=$mdm/.venv/bin/python
echo "== E005 (Qwen3-Embedding-4B PCA-512 text) vs E003 (CLIP) — $(date '+%F %T')"
for s in e005-train e005-eval e005-tb; do
    tmux has-session -t $s 2>/dev/null && printf '%-11s alive\n' $s || printf '%-11s NOT RUNNING\n' $s
done
[ -f $run/DONE ] && echo "FINISHED $(cat $run/DONE): see experiments/text_encoder/RESULTS.md"
[ -s $run/restarts.log ] && { echo "-- training restarts:"; tail -3 $run/restarts.log; }
$py - "$root" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); save = root / 'mdm_assets/save'
g = json.loads((root / 'mdm_assets/text_store/gates.json').read_text())
bad = [k for k, v in g.items() if not v['passed']]
print(f"-- checks: {len(g) - len(bad)}/{len(g)} passed" + (f"; FAILED: {bad}" if bad else ''))
def log(run):
    f = save / run / 'train_log.jsonl'
    return [json.loads(l) for l in f.read_text().splitlines() if l] if f.exists() else []
b, a = log('E005_qwen4b_text'), {r['step']: r for r in log('E003_mdm50_baseline')}
if not b:
    print('-- training: no log yet'); sys.exit()
last = b[-1]; steps = 200_000
recent = b[-20:]
la = [a[r['step']]['loss'] for r in recent if r['step'] in a]
import datetime as dt
t = lambda r: dt.datetime.strptime(r['time'], '%Y-%m-%d %H:%M:%S')
ref = next((r for r in b if (t(last) - t(r)).total_seconds() <= 3 * 3600), b[0])  # last ~3 h, evaluations included
rate = (last['step'] - ref['step']) / max((t(last) - t(ref)).total_seconds(), 1) if last is not ref else last['steps_per_sec']
eta_h = (steps - last['step']) / max(rate, 1e-6) / 3600
print(f"-- training: step {last['step']:,}/{steps:,} ({last['step'] / steps:.0%}) at {last['time']}, "
      f"{last['steps_per_sec']:.2f} steps/s now, {rate:.2f} steps/s over the last 3 h, ETA {eta_h:.1f} h (finish ~{(t(last) + dt.timedelta(hours=eta_h)):%H:%M})" + (', eval running' if last.get('eval_running') else ''))
if la:
    lb = [r['loss'] for r in recent]
    print(f"   loss (mean of last {len(lb)} logs): E005 {sum(lb) / len(lb):.4f}  vs  E003 at the same steps {sum(la) / len(la):.4f}")
PY
echo "-- evaluation queue:"
cd $mdm && [ -f save/E005_qwen4b_text/args.json ] && .venv/bin/python $root/experiments/baseline/watch.py --run save/E005_qwen4b_text --num_steps 200000 --list \
    | awk '{print $NF=="done"?"done":($NF=="checkpoint"?"waiting":$NF)}' | sort | uniq -c | tr '\n' ' '; echo
[ -f save/E005_qwen4b_text/eval/RUNNING ] && echo "   running now: $(cat save/E005_qwen4b_text/eval/RUNNING)"
echo "-- E005 vs E003 at the latest evaluated steps (val, EMA, CFG 2.5):"
cd $root && $py experiments/text_encoder/compare.py --brief
