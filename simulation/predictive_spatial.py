"""Online-in-simulation spatial replanning. No robot hardware interfaces."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.interpolate import CubicSpline
from run_joint_safety import (Audit, Tracker, STEP, ROOT, REF, MODEL, reference, simulate,
                              save_csv, MARGIN, RADIUS)

DURATION, BASE = reference(REF)
OUT = ROOT / "results_spatial"
GOAL = BASE(DURATION)[0]


def scene(index, holdout):
    accelerated = holdout == "accel"
    rng = np.random.default_rng((12100 if accelerated else 8100 if holdout else 4100)+index)
    if holdout:
        x = rng.uniform(.268,.315)
        speed = rng.uniform(.28,.62)*(-1 if index%2 else 1)
        crossing = rng.uniform(1.,1.65)
    else:
        x = .295+rng.uniform(-.018,.018)
        speed = (.32,.45,.58)[(index//2)%3]*(-1 if index%2 else 1)
        crossing = (1.25,1.55,1.05)[(index//6)%3]
    accel = rng.uniform(-.15,.15) if accelerated else 0.
    def truth(t):
        dt = t-crossing
        return np.array([x,.045+speed*dt+.5*accel*dt**2,.635])
    obs = np.array([truth(t) for t in np.arange(301)*STEP])+rng.normal(0,.003,(301,3))
    return truth, obs


def bridge(t, q, dq, delta, prior, seed=None, peak=.5):
    # Match measured q and dq, taper the correction, preserve the terminal joints.
    times = np.linspace(t,DURATION,81)
    u = np.linspace(0,1,len(times))[:,None]
    if seed is None:
        path = np.array([prior(s)[0] for s in times])
    else:
        # Retiming uses measured velocity in seconds from the first fit.
        # Sparse knots limit amplification of interpolation noise. Recheck the
        # resulting path independently against every predicted obstacle pose.
        knots = np.linspace(0,len(seed)-1,min(9,len(seed))).round().astype(int)
        data = np.array(seed[knots],dtype=float,copy=True)
        data[0],data[-1] = q,GOAL
        path = CubicSpline(t+(DURATION-t)*knots/(len(seed)-1),data,
                           bc_type=((1,dq),(1,np.zeros(7))))(times)
    path += (1-u)**3 * (q-path[0])
    path += u**3 * (GOAL-path[-1])
    z = u*(1-peak) / (peak + (1-2*peak)*u)
    path += 64*z**3*(1-z)**3 * delta
    return CubicSpline(times,path,bc_type=((1,dq),(1,np.zeros(7))))


def sample_spline(path, t):
    if t >= DURATION:
        return GOAL.copy(),np.zeros(7),np.zeros(7)
    return path(t),path(t,1),path(t,2)


def candidates():
    for size in (.16,.30,.46,.62):
        for j in (3,1,5,0,2):
            for sign in (1,-1):
                yield np.eye(7)[j]*size*sign


    for first, second in ((1,3),(1,5),(3,5),(0,3),(2,3),(0,1)):
        for size in (.34,.52,.68):
            for sign in (1,-1):
                for other in (1,-1):
                    yield size*(sign*np.eye(7)[first]+other*np.eye(7)[second])


class Spatial:
    def __init__(self,a,obs,gpu=None):
        self.a, self.obs, self.gpu = a,obs,gpu
        self.tracker = Tracker(obs[0])
        self.index = 0
        self.path = None
        self.events = []
        self.failed = False
        self.next_check = .4
        self.checks = []

    def ref(self,t):
        return BASE(t) if self.path is None else sample_spline(self.path,t)

    def check(self,t,q,dq):
        pos,vel = self.tracker.x[:3],self.tracker.x[3:]
        ts = np.linspace(t,DURATION,max(2,int(np.ceil((DURATION-t)/.025))+1))
        centers = pos+(ts-t)[:,None]*vel
        old = np.array([self.ref(s)[0] for s in ts])
        gaps = [self.a.world(v,c)[0] for v,c in zip(old,centers)]
        if min(gaps) >= .028:
            return
        k = int(np.argmin(gaps))
        event = dict(t_s=t, predicted_hit_s=float(ts[k]), old_min_mm=min(gaps)*1000,
                     measured_q=q.tolist(), velocity=vel.tolist(),attempts=0)
        self.events.append(event)
        event["reject_counts"] = Counter()
        if self.gpu is None:
            if self.search(t,q,dq,ts,centers,k,gaps,old,event,None):
                return
        else:
            event["gpu_calls"] = []
            for mode in ("swept","static_seed"):
                seed,info = self.gpu(q,GOAL,centers,k,mode)
                info.update(mode=mode)
                event["gpu_calls"].append(info)
                if seed is None:
                    continue
                if self.search(t,q,dq,ts,centers,k,gaps,old,event,seed):
                    event["accepted_mode"] = mode
                    return
        event["status"] = "NO_VALID_ROUTE"
        self.failed = True

    def search(self,t,q,dq,ts,centers,k,gaps,old,event,seed):
        options = [(v,seed) for v in candidates()]
        if seed is not None:
            options.insert(0,(np.zeros(7),seed))
        counts = event["reject_counts"]
        # Concentrate the offset near the conflict if it occurs early or late.
        peak = float(np.clip((ts[k]-t)/(DURATION-t),.32,.68))
        options = list(options)
        proposals = [(v,s,.5) for v,s in options[:41]]
        if not getattr(self.a,"single_axis",False):
            proposals += [(v,s,peak) for v,s in options]
            proposals += [(v,s,.5) for v,s in options[41:]]
        for delta,seed,location in proposals:
            if getattr(self.a,"single_axis",False) and np.count_nonzero(delta)>1:
                break
            event["attempts"] += 1
            path = bridge(t,q,dq,delta,self.ref,seed,location)
            states = path(ts)
            if not np.isfinite(states).all():
                counts["nonfinite"] += 1
                continue
            if np.any(states < self.a.limits[:,0]) or np.any(states > self.a.limits[:,1]):
                counts["joint_limits"] += 1
                continue
            if np.max(abs(path(ts,1))) > 2.:
                counts["speed"] += 1
                continue
            if np.max(abs(path(path.x,2))) > 15.:
                counts["acceleration"] += 1
                continue
            worst = np.inf
            for i in np.argsort(gaps):
                gap = self.a.world(states[i],centers[i])[0]
                worst = min(worst,gap)
                if gap < .035:
                    counts["world"] += 1
                    break
                if self.a.self_min()[0] < .005:
                    counts["self"] += 1
                    break
            else:
                event.update(status="ACCEPTED",new_min_mm=worst*1000,
                             max_change_rad=float(np.max(abs(states-old))),
                             start_gap_rad=float(np.max(abs(path(t)-q))))
                self.path = path
                return True
        return False

    def __call__(self,t,q,dq):
        if self.failed:
            return self.stop,np.zeros(7),np.zeros(7)
        idx = int(round(t/.002))
        if idx%10==0 and t < DURATION:
            while self.index < idx//10:
                self.index += 1
                self.tracker.update(self.obs[self.index])
            if t+1e-8 >= self.next_check and t < DURATION-.2:
                begin = perf_counter()
                before = len(self.events)
                self.check(t,q,dq)
                ms = (perf_counter()-begin)*1000
                self.checks.append(ms)
                if before < len(self.events):
                    self.events[-1]["wall_ms"] = ms
                self.next_check = t+.10
                if self.failed:
                    self.stop = q.copy()
                    return self.stop,np.zeros(7),np.zeros(7)
        return self.ref(t)


def trial(a,i,holdout,gpu,out):
    truth,obs=scene(i,holdout)
    controller=Spatial(a,obs,gpu)
    run=simulate(MODEL,"computed_torque","nominal",DURATION,BASE,
                 feedback_reference=controller,hold_duration=.5)
    centers=np.array([truth(t) for t in run["time"]])
    audit,rows=a.trace(run["time"],run["qpos"],centers)
    err=float(np.max(abs(run["actual"][-1]-GOAL)))
    success=not (controller.failed or audit["contact"] or audit["limit_violation"] or err>.03)
    key=("accel" if holdout=="accel" else "holdout" if holdout else "main")+f"_{i:02d}"
    np.savez_compressed(out/(key+".npz"),time=run["time"],target=run["target"],
                        qpos=run["qpos"],centers=centers,gap_m=[r[1] for r in rows])
    return dict(scene=key,passed=success,margin_passed=success and audit["world_mm"]>=15,
                final_error_rad=err,events=controller.events,
                rejections=int(controller.failed),max_check_ms=max(controller.checks),**audit)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--single-axis",action="store_true")
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--count",type=int,choices=range(1,19),default=18)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    out=args.out or (ROOT/"results_spatial_gpu" if args.gpu else OUT)
    out.mkdir(exist_ok=True,parents=True)
    gpu=None
    if args.gpu:
        from spatial_gpu import CuroboRoute
        gpu=CuroboRoute()
    a=Audit()
    a.single_axis=args.single_axis
    results=[]
    for holdout in (False,True,"accel"):
        for i in range(args.count):
            row=trial(a,i,holdout,gpu,out)
            results.append(row)
            print(row["scene"],row["passed"],round(row["world_mm"],2),len(row["events"]),row["rejections"],flush=True)
            (out/"runs.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    summary={}
    for group in ("main","holdout","accel"):
        rows=[r for r in results if r["scene"].startswith(group)]
        summary[group]=dict(trials=len(rows),passed=sum(r["passed"] for r in rows),
            margin_passed=sum(r["margin_passed"] for r in rows),
            contacts=sum(r["contact"] for r in rows),rejections=sum(r["rejections"] for r in rows),
            worst_mm=min(r["world_mm"] for r in rows),
            changed=sum(any(e["status"]=="ACCEPTED" for e in r["events"]) for r in rows),
            max_check_ms=max(r["max_check_ms"] for r in rows))
    events=[e for r in results for e in r["events"]]
    report=json.dumps(dict(backend="cuRobo seed + CPU spline + MuJoCo" if gpu else "CPU spline",
        gpu_calls=Counter(c["mode"]+"/"+c["gpu_status"] for e in events for c in e.get("gpu_calls",[])),
        accepted_modes=Counter(e["accepted_mode"] for e in events if "accepted_mode" in e),
        rejected_candidates=sum((Counter(e["reject_counts"]) for e in events),Counter()),
        results=summary),indent=2)
    (out/"summary.json").write_text(report)
    print(report)


if __name__=="__main__":
    main()
