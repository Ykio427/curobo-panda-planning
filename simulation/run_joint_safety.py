"""Run offline Panda planning/control and moving-obstacle experiments."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from arm_clearance import Audit, ROOT, MODEL, MARGIN, RADIUS
from run_experiment import simulate, summarize, reference, TORQUE_LIMIT
import matplotlib.pyplot as plt

STATIC = np.array([.295, .045, .55])
REF = ROOT / "references/curobo_replanned.csv"
STEP = .02
POLICIES = ("open_loop", "snapshot", "predict")
METHODS = ("pd_gravity", "pid_gravity", "computed_torque")


class Tracker:
    """Constant velocity Kalman filter with 3 mm RMS noise per axis."""
    def __init__(self, z):
        self.x = np.r_[z, np.zeros(3)]
        self.p = np.diag([.003**2]*3 + [1.]*3)

    def update(self, z):
        f = np.eye(6)
        f[:3, 3:] = STEP*np.eye(3)
        g = np.vstack([.5*STEP**2*np.eye(3), STEP*np.eye(3)])
        p = f @ self.p @ f.T + .2**2 * (g @ g.T)
        k = np.linalg.solve(p[:3, :3] + .003**2*np.eye(3), p[:3]).T
        self.x = f @ self.x
        self.x += k @ (z - self.x[:3])
        self.p = p - k @ p[:3]


def schedule(audit, sample, duration, observations, policy, trigger=MARGIN):
    # Causal 50 Hz speed gate. Obstacle truth is withheld from all decisions.
    phase, rate, pauses, held = 0., 1., 0, False
    history = []
    tracker = Tracker(observations[0])
    for i, z in enumerate(observations):
        t = i*STEP
        if i:
            tracker.update(z)
        pos, vel = tracker.x[:3], tracker.x[3:]
        risk = False
        if policy != "open_loop":
            for ahead in np.arange(0., .801, .04):
                c = pos + vel*ahead if policy == "predict" else pos
                if audit.world(sample(min(duration, phase+ahead))[0], c)[0] < trigger:
                    risk = True
                    break
        pauses += int(risk and not held)
        held = risk
        history.append([t, phase, rate, *pos, *vel, int(risk)])
        if phase >= duration:
            break
        new_rate = np.clip(rate + (-.125 if risk else .125), 0., 1.)
        phase = min(duration, phase + STEP*(new_rate + rate)/2)
        rate = new_rate
    h = np.asarray(history)
    # Integrate a piecewise-linear speed command; clamp position at the goal.
    def retimed(t):
        if t >= h[-1,0]:
            return sample(h[-1,1])[0], np.zeros(7), np.zeros(7)
        k = min(int(t/STEP), len(h)-2)
        dt = t-h[k,0]
        acc = (h[k+1,2]-h[k,2])/STEP
        v = h[k,2]+dt*acc
        u = h[k,1]+dt*h[k,2]+.5*dt*dt*acc
        q, dq, ddq = sample(min(duration,u))
        return q, dq*v, ddq*v*v+dq*acc
    return h, retimed, pauses


def save_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def evaluate(a, out, name, run, centers, scenario):
    info, rows = a.trace(run["time"], run["qpos"], centers)
    stats = summarize(run, scenario)
    info.update(rmse_rad=stats["overall_rmse_rad"], saturation_pct=stats["saturated_cycle_percent"],
                final_max_error_rad=float(np.max(np.abs(run["actual"][-1]-run["target"][-1]))))
    save_csv(out/(name+".csv"), "time_s,world_m,link,self_m,pair", rows)
    return info, np.array([r[1] for r in rows])*1000


def experiment(out, count):
    out.mkdir(parents=True, exist_ok=True)
    a = Audit()
    duration, sample = reference(REF)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    static, moving = [], []
    times = np.arange(0, duration+.5, .002)
    plan, rows = a.trace(times, [sample(t)[0] for t in times], np.tile(STATIC,(len(times),1)))
    save_csv(out/"reference.csv","time_s,world_m,link,self_m,pair",rows)
    axes[0,0].plot(times,[r[1]*1000 for r in rows], "k--", label="Plan")
    for scenario in ("nominal","payload","push","payload_push","limited"):
        for method in METHODS:
            case = "payload_push" if scenario == "limited" else scenario
            limit = (lambda t: TORQUE_LIMIT*.65) if scenario == "limited" else None
            run = simulate(MODEL, method, case, duration, sample, torque_limit_at=limit, hold_duration=.5)
            info, gaps = evaluate(a,out,scenario+"_"+method,run,np.tile(STATIC,(len(run["time"]),1)),case)
            static.append(dict(scenario=scenario, method=method, **info))
            if scenario == "payload_push":
                axes[0,0].plot(run["time"],gaps,label=method)
            print(scenario,method,round(info["world_mm"],2),flush=True)
    heat = np.array([v["world_mm"] for v in static]).reshape(-1,3)
    ax = axes[0,1]
    ax.imshow(heat, cmap="RdYlGn",vmin=-25,vmax=35,aspect="auto")
    for (i,j),v in np.ndenumerate(heat):
        ax.text(j,i,f"{v:.1f}",ha="center",va="center")
    ax.set_xticks(range(3),["PD + g","PID + g","Computed torque"])
    ax.set_yticks(range(5),["Nominal","+ mass","Push","Mass + push","Reduced limits"])
    ax.set_title("Minimum tracked separation (mm)")
    for scene in range(count):
        rng = np.random.default_rng(4100+scene)
        speed = (.32,.45,.58)[(scene//2)%3] * (-1 if scene%2 else 1)
        crossing = (1.25,1.55,1.05)[(scene//6)%3]
        x = .295 + rng.uniform(-.018,.018)
        def truth(t):
            return np.array([x,.045+speed*(t-crossing),.635])
        obs = np.array([truth(t) for t in np.arange(301)*STEP])+rng.normal(0,.003,(301,3))
        for policy in POLICIES:
            name = f"scene{scene:02d}_{policy}"
            h, sampler, pauses = schedule(a,sample,duration,obs,policy)
            save_csv(out/(name+"_gate.csv"),"t,phase,rate,x,y,z,vx,vy,vz,risk",h)
            run = simulate(MODEL,"computed_torque","nominal",h[-1,0],sampler,hold_duration=.5)
            info, gaps = evaluate(a,out,name,run,[truth(t) for t in run["time"]],"nominal")
            finished = bool(h[-1,1] >= duration and info["final_max_error_rad"] < .03)
            passed = finished and not info["contact"] and not info["limit_violation"]
            moving.append(dict(scene=scene,policy=policy,speed_m_s=speed,x_m=x,crossing_s=crossing,
                               stops=pauses,duration_s=float(h[-1,0]),finished=finished,
                               passed=passed,**info))
            if scene == 0:
                axes[1,0].plot(run["time"],gaps,label=policy)
            print(name,round(info["world_mm"],2),passed,flush=True)
    summary = {}
    for policy in POLICIES:
        group = [v for v in moving if v["policy"]==policy]
        summary[policy] = dict(trials=count, passed=sum(v["passed"] for v in group),
                               contacts=sum(v["contact"] for v in group),
                               unfinished=sum(not v["finished"] for v in group),
                               min_mm=min(v["world_mm"] for v in group),
                               mean_schedule_s=float(np.mean([v["duration_s"] for v in group])))
    for ax,title in [(axes[0,0],"Static sphere | mass + push"),(axes[1,0],"Crossing sphere | scene 0")]:
        ax.axhline(0,color="firebrick",ls=":")
        ax.axhline(1000*MARGIN,color="grey",ls="--",lw=.8)
        ax.set(title=title,xlabel="Time (s)",ylabel="Signed gap (mm)")
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    ax=axes[1,1]
    bars=ax.bar(POLICIES,[summary[p]["passed"] for p in POLICIES],color=["#ad4643","#efaa44","#16857d"])
    ax.bar_label(bars)
    ax.set(ylim=(0,count+1),title=f"Completed without sampled contact | {count} crossings")
    fig.savefig(out/"audit.png",dpi=145)
    plt.close(fig)
    result=dict(radius_m=RADIUS,margin_m=MARGIN,static_center=STATIC.tolist(),reference=plan,
                static=static,moving=moving,summary=summary)
    for label,group in [("static",static),("moving",moving)]:
        save_csv(out/(label+".csv"),",".join(group[0]),[v.values() for v in group])
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scenes",type=int,default=18,choices=range(1,19))
    parser.add_argument("--out",type=Path,default=ROOT/"results_joint_safety")
    args=parser.parse_args()
    experiment(args.out,args.scenes)
