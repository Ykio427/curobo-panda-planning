import numpy as np
import json,csv,sys
from pathlib import Path
def report(out,rows,backend,jobs):
    tests=[x for x in rows if x['kind']=='cross']
    valid=[x for x in tests if x['stage']!='error']
    events=[e for x in valid for e in x['events'] if 'worker_ms' in e]
    def dist(vals):
        return dict(n=len(vals),p50=float(np.median(vals)),p95=float(np.percentile(vals,95)),maximum=max(vals)) if vals else None
    controls={x['kind']:x for x in rows if x['kind']!='cross'}
    clear=controls['clear']
    block=controls['blocked']
    summary=dict(backend=backend,jobs=jobs,requested=len(tests),measured=len(valid),
        completed=sum(x['success'] for x in valid),replanned=sum(bool(x['events']) for x in valid),
        failed_seeds=[x['seed'] for x in tests if not x['success']],
        contacts=sum(bool(x['min_gap_mm']<=0) for x in valid),
        min_gap_mm=min((x['min_gap_mm'] for x in valid),default=None),
        placement_mm=dist([x['error_mm'] for x in valid if x['success']]),
        worker_ms=dist([e['worker_ms'] for e in events]),
        gpu_ms=dist([e['gpu_update_solve_ms'] for e in events if 'gpu_update_solve_ms' in e]),
        max_cycle_ms=max((x['cycle_max_ms'] for x in valid),default=None),
        cycles=sum(x['cycles'] for x in valid),over_2ms=sum(x['cycles_over_2ms'] for x in valid),
        scans=sum(x['checks'] for x in valid),scans_over_100ms=sum(x['checks_over_100ms'] for x in valid),
        workers_over_100ms=sum(e['worker_ms']>100 for e in events),
        clear_ok=clear['success'] and not clear['events'],
        blocked_ok=block['stage']=='hold' and block['held_at_end'] and bool(block['min_gap_mm']>15))
    (out/'report.json').write_text(json.dumps(dict(summary=summary,runs=rows),indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    with (out/'runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames='kind seed stage success min_gap_mm error_mm cycle_max_ms cycle_p95_ms cycles cycles_over_2ms checks checks_over_100ms error'.split(),extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary,indent=2),flush=True)
    print('Report:',out/'report.json')
    if summary['failed_seeds'] or not (summary['clear_ok'] and summary['blocked_ok']):raise SystemExit(2)
if __name__=='__main__':
    p=Path(sys.argv[1])
    report(p,[json.loads(l) for l in (p/'runs.jsonl').read_text().splitlines()],sys.argv[2],int(sys.argv[3]))

