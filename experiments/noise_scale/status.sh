#!/usr/bin/env bash
# E006 at a glance (any time, from anywhere):  experiments/noise_scale/status.sh
# E006c (s=2.5):  NAME=E006c RUN=E006c_noise_scale2.5 S=2.5 TAG=e006c experiments/noise_scale/status.sh
name=${NAME:-E006}; rn=${RUN:-E006_noise_scale5}; S=${S:-5}; tag=${TAG:-e006}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mdm=$root/baselines/mdm
run=$mdm/save/$rn
py=$mdm/.venv/bin/python
echo "== $name (noise scale s=$S) vs E005d (s=1) — $(date '+%F %T')"
for s in $tag-train $tag-eval $tag-tb; do
    tmux has-session -t $s 2>/dev/null && printf '%-12s alive\n' $s || printf '%-12s NOT RUNNING\n' $s
done
[ -f $run/DONE ] && echo "FINISHED $(cat $run/DONE): see experiments/noise_scale/$([ $name = E006 ] && echo RESULTS.md || echo RESULTS_$name.md)"
[ -s $run/restarts.log ] && { echo "-- training restarts:"; tail -3 $run/restarts.log; }
[ -s $run/train.stderr.log ] && grep -q "Error\|Traceback" $run/train.stderr.log && \
    { echo "-- last error in train.stderr.log:"; grep -B2 -A3 "Error" $run/train.stderr.log | tail -6; }
$py - "$root" "$name" "$rn" "$S" "$tag" <<'PY'
import datetime as dt, json, sys
from pathlib import Path
root = Path(sys.argv[1]); save = root / 'mdm_assets/save'; name, rn, S, tag = sys.argv[2:6]
g = json.loads((root / 'mdm_assets/text_store/gates.json').read_text())
tk = {k: v for k, v in g.items() if k.startswith('noise.')}
bad = [k for k, v in tk.items() if not v['passed']]
print(f"-- E006 (noise scale) pre-launch checks: {len(tk) - len(bad)}/{len(tk)} passed" + (f"; FAILED: {bad}" if bad else ''))
def log(run):
    f = save / run / 'train_log.jsonl'
    return [json.loads(l) for l in f.read_text().splitlines() if l] if f.exists() else []
c, b = log(rn), {r['step']: r for r in log('E005d_qwen4b_xattn')}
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
    print('   WARNING: no training log for > 15 min. Check: tmux attach -t ' + tag + '-train')
recent = c[-20:]
lb = [b[r['step']]['loss'] for r in recent if r['step'] in b]
if lb:
    lc = [r['loss'] for r in recent if r['step'] in b]
    print(f"   loss (mean of last {len(lc)} logs; s={S} is higher by design, {float(S) ** 2:g}x lower SNR): {name} {sum(lc) / len(lc):.4f}  vs  E005d at the same steps {sum(lb) / len(lb):.4f}")
PY
echo "-- evaluation queue:"
cd $mdm && [ -f save/$rn/args.json ] && .venv/bin/python $root/experiments/baseline/watch.py --run save/$rn --num_steps 200000 --schedule lean --list \
    | awk '{print $NF=="done"?"done":($NF=="checkpoint"?"waiting":$NF)}' | sort | uniq -c | tr '\n' ' '; echo
[ -f save/$rn/eval/RUNNING ] && echo "   running now: $(cat save/$rn/eval/RUNNING)"
echo "-- $name vs E005d so far (checks every 5k, paired; benchmark at 50k/100k/150k + 170k-200k):"
cd $root && $py experiments/noise_scale/compare.py --brief --run $rn --name $name --s $S
