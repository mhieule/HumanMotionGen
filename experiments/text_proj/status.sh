#!/usr/bin/env bash
# E005c at a glance (any time, from anywhere):  experiments/text_proj/status.sh
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mdm=$root/baselines/mdm
run=$mdm/save/E005c_qwen4b_learnedproj
py=$mdm/.venv/bin/python
echo "== E005c (learned text projection, start = PCA) vs E005b (fixed PCA) — $(date '+%F %T')"
for s in e005c-train e005c-eval e005c-tb; do
    tmux has-session -t $s 2>/dev/null && printf '%-12s alive\n' $s || printf '%-12s NOT RUNNING\n' $s
done
[ -f $run/DONE ] && echo "FINISHED $(cat $run/DONE): see experiments/text_proj/RESULTS.md"
[ -s $run/restarts.log ] && { echo "-- training restarts:"; tail -3 $run/restarts.log; }
[ -s $run/train.stderr.log ] && grep -q "Error\|Traceback" $run/train.stderr.log && \
    { echo "-- last error in train.stderr.log:"; grep -B2 -A3 "Error" $run/train.stderr.log | tail -6; }
$py - "$root" <<'PY'
import datetime as dt, json, sys
from pathlib import Path
root = Path(sys.argv[1]); save = root / 'mdm_assets/save'
g = json.loads((root / 'mdm_assets/text_store/gates.json').read_text())
tk = {k: v for k, v in g.items() if k.startswith('proj.')}
bad = [k for k, v in tk.items() if not v['passed']]
print(f"-- E005c pre-launch checks: {len(tk) - len(bad)}/{len(tk)} passed" + (f"; FAILED: {bad}" if bad else ''))
def log(run):
    f = save / run / 'train_log.jsonl'
    return [json.loads(l) for l in f.read_text().splitlines() if l] if f.exists() else []
c, b = log('E005c_qwen4b_learnedproj'), {r['step']: r for r in log('E005b_qwen4b_tokens')}
if not c:
    print('-- training: no log yet'); sys.exit()
last = c[-1]; steps = 200_000
t = lambda r: dt.datetime.strptime(r['time'], '%Y-%m-%d %H:%M:%S')
ref = next((r for r in c if (t(last) - t(r)).total_seconds() <= 3 * 3600), c[0])
rate = (last['step'] - ref['step']) / max((t(last) - t(ref)).total_seconds(), 1) if last is not ref else last['steps_per_sec']
eta_h = (steps - last['step']) / max(rate, 1e-6) / 3600
age = (dt.datetime.now() - t(last)).total_seconds() / 60
print(f"-- training: step {last['step']:,}/{steps:,} ({last['step'] / steps:.0%}), last log {age:.0f} min ago; "
      f"{last['steps_per_sec']:.2f} steps/s now, {rate:.2f} over the last 3 h; ETA {eta_h:.1f} h "
      f"(finish ~{(t(last) + dt.timedelta(hours=eta_h)):%a %H:%M}; then ~1 h of evaluation)" + (', eval running' if last.get('eval_running') else ''))
if age > 15 and last['step'] < steps:
    print('   WARNING: no training log for > 15 min. Check: tmux attach -t e005c-train')
recent = c[-20:]
lb = [b[r['step']]['loss'] for r in recent if r['step'] in b]
if lb:
    lc = [r['loss'] for r in recent if r['step'] in b]
    print(f"   loss (mean of last {len(lc)} logs): E005c {sum(lc) / len(lc):.4f}  vs  E005b at the same steps {sum(lb) / len(lb):.4f}")
PY
echo "-- evaluation queue:"
cd $mdm && [ -f save/E005c_qwen4b_learnedproj/args.json ] && .venv/bin/python $root/experiments/baseline/watch.py --run save/E005c_qwen4b_learnedproj --num_steps 200000 --schedule lean --list \
    | awk '{print $NF=="done"?"done":($NF=="checkpoint"?"waiting":$NF)}' | sort | uniq -c | tr '\n' ' '; echo
[ -f save/E005c_qwen4b_learnedproj/eval/RUNNING ] && echo "   running now: $(cat save/E005c_qwen4b_learnedproj/eval/RUNNING)"
echo "-- E005c vs E005b so far (checks every 5k, paired; benchmark at 50k/100k/150k + 170k-200k):"
cd $root && $py experiments/text_proj/compare.py --brief
