"""Moving obstacle during loaded Panda transport, simulation only."""
from concurrent.futures import ThreadPoolExecutor
import argparse, tempfile, time
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.interpolate import CubicSpline
from transfer import A,B,UP,ROOT,model,locate,ik,route,smooth,json

DT=.002
def scene(seed,kind):
    rng=np.random.default_rng(seed)
    start=A+np.r_[rng.uniform(-.025,.025,2),0.]
    end=B+np.r_[rng.uniform(-.025,.025,2),0.]
    base=(start+end)/2
    base[2]=UP
    center=base+rng.uniform(-.014,.014,3)
    vel=np.array([rng.uniform(.105,.17),0.,0.])
    if kind=="clear":center[1]+=.62
    if kind=="blocked":
        center=end.copy()
        center[2]=UP
        vel[:]=0
    return start,end,float(rng.uniform(.04,.061)),float(rng.uniform(2.61,2.70)),center,vel

def xyz(m,d):
    return d.body("hand").xpos+d.body("hand").xmat.reshape(3,3)[:,2]*.103

def solve_curve(m,s,q,ts,poses):
    joints=[]
    for p in poses:
        q=ik(m,s,q,p)
        joints.append(q)
    return CubicSpline(ts,joints,bc_type="clamped")

def clearance(m,d,ids,ball):
    return min(mj.mj_geomDistance(m,d,g,ball,3,None) for g in ids)

def forecast(m,s,ids,ball,curve,times,centers,offset):
    # Propagate the measured hand-to-load transform on scratch data only.
    low=3.
    for q,c in zip(curve(times),centers):
        s.qpos[:7]=q
        s.mocap_pos[0]=c
        mj.mj_kinematics(m,s)
        h=s.body("hand")
        s.qpos[9:12]=h.xpos+h.xmat.reshape(3,3)@offset
        mj.mj_fwdPosition(m,s)
        low=min(low,clearance(m,s,ids,ball))
    return low

def plan(m,d,s,goal,center,v,radius,gpu,ids,ball,offset):
    q=d.qpos[:7].copy()
    target=ik(m,s,q,goal)
    duration=2.2
    ts=np.linspace(0,duration,56)
    predicted=center+ts[:,None]*v
    diag={}
    if gpu:
        k=np.argmin(np.linalg.norm(predicted-(xyz(m,d)+goal)/2,axis=1))
        seed,diag=gpu(q,target,predicted,k,padding=radius+.01)
        if seed is None:
            swept=diag
            seed,diag=gpu(q,target,predicted,k,mode="static_seed")
            diag["swept_failure"]=swept
            diag["seed_mode"]="static_seed"
            if seed is None:return None,diag
        else:
            diag["seed_mode"]="swept"
        ix=np.unique(np.linspace(0,len(seed)-1,12).round().astype(int))
        points=seed[ix].copy()
        points[0],points[-1]=q,target
        base=CubicSpline(duration*ix/(len(seed)-1),points,bc_type="clamped")
    else:
        u=smooth(ts/duration)[:,None]
        base=solve_curve(m,s,q,ts,xyz(m,d)+u*(goal-xyz(m,d)))
    # Adapt the via point to the predicted crossing and the measured grasp.
    mid=base(duration/2)
    s.qpos[:7]=mid
    mj.mj_fwdPosition(m,s)
    origin=xyz(m,s)
    for dz,dx in [(0,0),(radius+.145,0),(.13,.12),(.13,-.12),(.22,0)]:
        try:delta=ik(m,s,mid,origin+[dx,0,dz])-mid
        except ValueError:continue
        path=CubicSpline(ts,base(ts)+np.sin(np.pi*ts[:,None]/duration)**4*delta,bc_type='clamped')
        qs=path(ts)
        if (not np.isfinite(qs).all() or np.any(qs<m.jnt_range[:7,0]) or np.any(qs>m.jnt_range[:7,1])
            or abs(path(ts,1)).max()>2 or abs(path(ts,2)).max()>15):continue
        gap=forecast(m,s,ids,ball,path,ts,predicted,offset)
        if gap>.04:
            diag.update(predicted_gap_mm=gap*1000,via_dx_m=dx,via_dz_m=dz)
            return path,diag
    return None,diag

def descent(m,s,q,goal):
    ts=np.linspace(0,2.7,136)
    return solve_curve(m,s,q,ts,[goal+[0,0,-.186*smooth(x)+.19*smooth((x-1.5)/.95)] for x in ts])

def scan(m,state,ids,ball,ref,ts,centers,offset):
    scratch=mj.MjData(m)
    scratch.qpos[:]=state
    return forecast(m,scratch,ids,ball,ref,ts,centers,offset)

def background(m,state,goal,pos,vel,r,gpu,ids,ball,offset):
    begin=time.perf_counter()
    d,s=mj.MjData(m),mj.MjData(m)
    d.qpos[:]=state
    s.qpos[:]=state
    mj.mj_forward(m,d)
    path,info=plan(m,d,s,goal,pos,vel,r,gpu,ids,ball,offset)
    if path is not None:
        path.descent=descent(m,s,path(2.2),goal)
    info['worker_ms']=1000*(time.perf_counter()-begin)
    return path,info

def run(seed,kind,gpu,out):
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(time.sleep,0).result()
        return simulate_loaded(seed,kind,gpu,out,pool)

def simulate_loaded(seed,kind,gpu,out,pool):
    a,b,r,appear,c,v=scene(seed,kind)
    m=model(a,b,r)
    d,s=mj.MjData(m),mj.MjData(m)
    q=np.array([0.,-.5,0.,-2.,0.,1.5,.785])
    d.qpos[:7]=q
    d.qpos[7:9]=.04
    d.mocap_pos[0]=[3,3,3]
    mj.mj_forward(m,d)
    start=locate(m,d)
    knots=np.linspace(0,4.5,226)
    goal=np.r_[b[:2],UP]
    poses=[route(t,start,0) if t<=2.5 else np.r_[start[:2],UP]+smooth((t-2.5)/2)*(goal-np.r_[start[:2],UP]) for t in knots]
    ref=solve_curve(m,s,q,knots,poses)
    placement=descent(m,s,ref(4.5),goal)
    monitor=None
    d.qpos[:7]=ref(0)
    ball=m.geom("ball").id
    parcel=m.geom("parcel").id
    ids=list(map(int,np.flatnonzero(m.geom_group==3)))+[parcel]
    fingers={m.body(k).id for k in ['left_finger','right_finger']}
    records,obs,cycles,checks,events=[],[],[],[],[]
    stage="direct"
    end=4.5
    release=1e5
    stop=None
    data=np.empty((6000,22))
    for n in range(6000):
        tic=time.perf_counter()
        t=n*DT
        if t>=appear:d.mocap_pos[0]=c+(t-3.5)*v
        mj.mj_forward(m,d)
        gap=clearance(m,d,ids,ball)
        touch={int(m.geom_bodyid[g]) for contact in d.contact if parcel in contact.geom for g in contact.geom}
        data[n,0]=t
        data[n,1:17]=d.qpos
        data[n,17:20]=d.mocap_pos[0]
        data[n,20:]=gap,len(fingers&touch)
        if n%10==0 and t>=appear:
            obs.append((t,d.mocap_pos[0].copy()))
        if monitor is not None and monitor.done():
            risk=monitor.result()
            monitor=None
            checks.append(1000*(time.perf_counter()-scan_start))
            if risk<.028 or checks[-1]>100:
                stop=t
                stage='brake' if len(events)<2 else 'hold'
                events.append(dict(stop_s=t,predicted_mm=risk*1000))
                hold=d.qpos[:7].copy()
        if monitor is None and len(obs)>=5 and n%50==0 and stage in ('direct','resume','brake'):
            tick=time.perf_counter()
            samples=obs[-8:]
            vel,pos=np.polyfit(np.array([x[0]-t for x in samples]),[x[1] for x in samples],1)
            s.qpos[:]=d.qpos
            h=d.body('hand')
            offset=h.xmat.reshape(3,3).T@(d.qpos[9:12]-h.xpos)
            if stage=='brake' and t-stop>=.26 and abs(d.qvel[:7]).max()<.04:
                submitted=time.perf_counter()
                sent=t
                task=pool.submit(background,m,d.qpos.copy(),goal.copy(),pos.copy(),vel.copy(),r,gpu,ids,ball,offset.copy())
                events[-1].update(stopped_q=d.qpos[:7].tolist(),submit_s=t,hold_cycles=0)
                stage='pending'
            elif stage in ('direct','resume') and t<end:
                ts=np.linspace(t,end,max(2,int((end-t)/.04)+2))
                scan_start=tick
                scan_t=t
                monitor=pool.submit(scan,m,d.qpos.copy(),ids,ball,ref,ts,pos+(ts-t)[:,None]*vel,offset)
        if stage=='pending':
            ev=events[-1]
            if t-sent>1.5 or time.perf_counter()-submitted>1.5:
                stage='hold'
                ev['reason']='timeout'
            elif task.done():
                path,info=task.result()
                ev.update(info,submit_to_result_ms=1000*(time.perf_counter()-submitted))
                if path is None:
                    stage='hold'
                    ev['reason']='no_valid_path'
                else:
                    stage='validate'
                    samples=obs[-8:]
                    vel,pos=np.polyfit(np.array([x[0]-t for x in samples]),[x[1] for x in samples],1)
                    h=d.body('hand')
                    offset=h.xmat.reshape(3,3).T@(d.qpos[9:12]-h.xpos)
                    ts=np.linspace(0,2.2,56)
                    verify_t=t
                    verify_start=time.perf_counter()
                    verify=pool.submit(scan,m,d.qpos.copy(),ids,ball,path,ts,pos+ts[:,None]*vel,offset)
        if stage=='pending':
            ev['hold_cycles']+=1
        if stage=='validate' and verify.done():
            updated=verify.result()
            age=max(t-verify_t,time.perf_counter()-verify_start)
            ev["recheck_mm"]=updated*1000
            checks.append(age*1000)
            if (age>.1 or len(fingers&touch)<2 or updated-age*np.linalg.norm(vel)<.035
                or abs(d.qpos[:7]-path(0)).max()>.01):
                stage='hold'
                ev['reason']='recheck'
            else:
                stage='resume'
                ev['resume_s']=t
                end=t+2.2
                placement=path.descent
                ref=path
                ref.x=ref.x+t
        if stage in ('direct','resume') and t>=end:
            if monitor is not None:
                hold=d.qpos[:7].copy()
                stop=t
                stage='hold'
                monitor=None
            else:
                stage='place'
                release=t+1.05
                ref=placement
                ref.x=ref.x+t
        if stage in ('brake','pending','validate','hold'):
            cmd=hold
        else:
            cmd=ref(t)+.1*ref(t,1)
        d.ctrl[:7]=cmd+d.qfrc_bias[:7]/m.actuator_gainprm[:7,0]
        d.ctrl[7]=255*(1-smooth((t-1.15)/.32)+smooth((t-release)/.32))
        mj.mj_step(m,d)
        cycles.append(1000*(time.perf_counter()-tic))
        if monitor is not None or stage=='validate':
            start,sim=(scan_start,scan_t) if monitor is not None else (verify_start,verify_t)
            delay=start+t-sim+DT-time.perf_counter()
            if delay>0:time.sleep(delay)
        if stage=='pending':
            # Wall pacing only while waiting. No polling sleep in measured compute time.
            delay=submitted+(t-sent)+DT-time.perf_counter()
            if delay>0:time.sleep(delay)
        if (stage=='place' and t>=end+2.698) or (stage=='hold' and t>stop+1.5):break
    data=data[:n+1]
    np.save(out/f'{kind}_{seed}.npy',data)
    carry=data[(data[:,0]>=2.5)&(data[:,0]<=min(end,t))]
    err=float(np.linalg.norm(data[-1,10:13]-b)*1000)
    success=bool(stage=='place' and err<15 and data[:,-2].min()>.015 and carry[:,12].min()>.28 and
                 np.mean(carry[:,-1]==2)>.95 and data[-1,-1]==0 and np.ptp(data[-100:,10:13],axis=0).max()<.001)
    return dict(scan_max_ms=max(checks,default=0),seed=seed,kind=kind,start=a.tolist(),goal=b.tolist(),radius_m=r,appear_s=appear,
        center_at_3_5=c.tolist(),velocity=v.tolist(),stage=stage,events=events,success=success,
        min_gap_mm=data[:,-2].min()*1000,error_mm=err if stage=='place' else None,
        held_at_end=bool(data[-1,-1]==2),cycle_max_ms=max(cycles),cycle_p95_ms=np.percentile(cycles,95),
        cycles_over_2ms=sum(x>2 for x in cycles),cycles=len(cycles),checks_over_100ms=sum(x>100 for x in checks),checks=len(checks))

def trial(pair):
    kind,i,out=pair
    try:return run(i,kind,device,out)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return dict(kind=kind,seed=i,success=False,stage="error",error=str(exc))

device=None
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import csv
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--count',type=int,default=100)
    parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args()
    if args.gpu and args.jobs!=1:parser.error("Use one GPU process")
    out=Path(tempfile.mkdtemp(prefix='phase1-',dir=ROOT))
    print(out,flush=True)
    if args.gpu:
        from spatial_gpu import CuroboRoute
        device=CuroboRoute()
    jobs=[('cross',i,out) for i in range(args.count)]+[('clear',0,out),('blocked',0,out)]
    rows=[]
    pool=ProcessPoolExecutor(args.jobs) if args.jobs>1 else None
    for row in (pool.map(trial,jobs) if pool else map(trial,jobs)):
        rows.append(row)
        print(row['kind'],row['seed'],row['stage'],row['success'],flush=True)
        with (out/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    if pool:pool.shutdown()
    from phase_report import report
    report(out,rows,'cuRobo' if device else 'CPU IK',args.jobs)
