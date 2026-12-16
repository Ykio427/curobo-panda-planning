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

def background(m,state,goal,pos,vel,r,gpu,ids,ball,offset):
    begin=time.perf_counter()
    d,s=mj.MjData(m),mj.MjData(m)
    d.qpos[:]=state
    s.qpos[:]=state
    mj.mj_forward(m,d)
    path,info=plan(m,d,s,goal,pos,vel,r,gpu,ids,ball,offset)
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
    for n in range(6000):
        tic=time.perf_counter()
        t=n*DT
        if t>=appear:d.mocap_pos[0]=c+(t-3.5)*v
        mj.mj_forward(m,d)
        gap=clearance(m,d,ids,ball)
        touch={int(m.geom_bodyid[g]) for contact in d.contact if parcel in contact.geom for g in contact.geom}
        records.append(np.r_[t,d.qpos,d.mocap_pos[0],gap,len(fingers&touch)])
        if n%10==0 and t>=appear:
            obs.append((t,d.mocap_pos[0].copy()))
        if len(obs)>=5 and n%50==0 and stage in ('direct','resume','brake'):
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
                risk=forecast(m,s,ids,ball,ref,ts,pos+(ts-t)[:,None]*vel,offset)
                if risk<.028:
                    stop=t
                    stage='brake' if len(events)<2 else 'hold'
                    events.append(dict(stop_s=t,predicted_mm=risk*1000))
                    hold=d.qpos[:7].copy()
            checks.append(1000*(time.perf_counter()-tick))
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
            else:
                ev['hold_cycles']+=1
        if stage=='validate':
            samples=obs[-8:]
            vel,pos=np.polyfit(np.array([x[0]-t for x in samples]),[x[1] for x in samples],1)
            h=d.body('hand')
            offset=h.xmat.reshape(3,3).T@(d.qpos[9:12]-h.xpos)
            s.qpos[:]=d.qpos
            ts=np.linspace(0,2.2,56)
            updated=forecast(m,s,ids,ball,path,ts,pos+ts[:,None]*vel,offset)
            ev["recheck_mm"]=updated*1000
            if len(fingers&touch)<2 or updated<.035 or abs(d.qpos[:7]-path(0)).max()>.01:
                stage='hold'
            else:
                stage='resume'
                events[-1]['resume_s']=t
                end=t+2.2
                ref=CubicSpline(path.x+t,path(path.x),bc_type='clamped')
        if stage in ('direct','resume') and t>=end:
            stage='place'
            release=t+1.05
            ts=np.linspace(0,2.7,136)
            ref=solve_curve(m,s,ref(end),ts+t,[goal+[0,0,-.186*smooth(x)+.19*smooth((x-1.5)/.95)] for x in ts])
        if stage in ('brake','pending','hold'):
            cmd=hold
        else:
            cmd=ref(t)+.1*ref(t,1)
        d.ctrl[:7]=cmd+d.qfrc_bias[:7]/m.actuator_gainprm[:7,0]
        d.ctrl[7]=255*(1-smooth((t-1.15)/.32)+smooth((t-release)/.32))
        mj.mj_step(m,d)
        cycles.append(1000*(time.perf_counter()-tic))
        if stage=='pending':
            # Wall pacing only while waiting. No polling sleep in measured compute time.
            delay=submitted+(t-sent)+DT-time.perf_counter()
            if delay>0:time.sleep(delay)
        if (stage=='place' and t>=end+2.698) or (stage=='hold' and t>stop+1.5):break
    data=np.array(records)
    np.save(out/f'{kind}_{seed}.npy',data)
    carry=data[(data[:,0]>=2.5)&(data[:,0]<=min(end,t))]
    err=float(np.linalg.norm(data[-1,10:13]-b)*1000)
    success=bool(stage=='place' and err<15 and data[:,-2].min()>.015 and carry[:,12].min()>.28 and
                 np.mean(carry[:,-1]==2)>.95 and data[-1,-1]==0 and np.ptp(data[-100:,10:13],axis=0).max()<.001)
    return dict(seed=seed,kind=kind,start=a.tolist(),goal=b.tolist(),radius_m=r,appear_s=appear,
        center_at_3_5=c.tolist(),velocity=v.tolist(),stage=stage,events=events,success=success,
        min_gap_mm=data[:,-2].min()*1000,error_mm=err if stage=='place' else None,
        held_at_end=bool(data[-1,-1]==2),cycle_max_ms=max(cycles),cycle_p95_ms=np.percentile(cycles,95),
        cycles_over_2ms=sum(x>2 for x in cycles),cycles=len(cycles),checks_over_100ms=sum(x>100 for x in checks),checks=len(checks))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--count',type=int,default=4)
    args=parser.parse_args()
    out=Path(tempfile.mkdtemp(prefix='loaded-',dir=ROOT))
    print(out,flush=True)
    gpu=None
    if args.gpu:
        from spatial_gpu import CuroboRoute
        gpu=CuroboRoute()
    rows=[]
    for kind,i in [('cross',i) for i in range(args.count)]+[('clear',0),('blocked',0)]:
        try:
            row=run(i,kind,gpu,out)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            row=dict(kind=kind,seed=i,success=False,stage="error",error=str(exc))

        rows.append(row)
        print(json.dumps(row),flush=True)
        (out/'report.json').write_text(json.dumps(dict(backend='cuRobo' if gpu else 'CPU',runs=rows),indent=2))

    def expected(x):
        if x['kind']=='blocked':
            return x['stage']=='hold' and x['held_at_end'] and x['min_gap_mm']>15
        return x['success'] and bool(x['events'])==(x['kind']=='cross')
    print('Report:',out/'report.json')
    print('Expected outcomes:',sum(map(expected,rows)), '/',len(rows))
    cross=[r for r in rows if r['kind']=='cross' and r['stage']!='error']
    events=[e for r in cross for e in r['events'] if 'worker_ms' in e]
    print('Crossing summary:',json.dumps(dict(
        completed=sum(r['success'] for r in cross),requested=args.count,
        worker_over_100ms=sum(e['worker_ms']>100 for e in events),
        hold_cycles=sum(e['hold_cycles'] for e in events),
        max_cycle_ms=max((r['cycle_max_ms'] for r in cross),default=None),
        cycles_over_2ms=sum(r['cycles_over_2ms'] for r in cross))))
    if not all(map(expected,rows)):raise SystemExit(2)
