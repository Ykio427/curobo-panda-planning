"""Free-body grasp and moving-obstacle transport in MuJoCo. Simulation only."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results_transfer"
OUT.mkdir(exist_ok=True)
A=np.array([.46,-.245,.15])
B=np.array([.46,.245,.15])
UP=.34
OPT=mj.MjvOption()
OPT.geomgroup[3]=0

def model(start=A,goal=B,radius=.055):
    xml=ET.parse(ROOT/"model/panda.xml").getroot()
    xml.remove(xml.find("keyframe"))
    xml.find("compiler").set("meshdir",(ROOT/"model/assets").as_posix())
    xml.find("option").attrib.update(cone="elliptic",impratio="10",timestep="0.002")
    for g in xml.findall(".//body[@name='left_finger']/geom")+xml.findall(".//body[@name='right_finger']/geom"):
        if 'visual' not in g.get('class',''):
            g.attrib.update(friction="1.6 .01 .001",condim="4",solref=".006 1")
    xml.find("./actuator/general[@name='actuator8']").attrib.update(gainprm=".23529411765",biasprm="0 -1500 -40")
    vis=ET.SubElement(xml,"visual")
    ET.SubElement(vis,"global",offwidth="960",offheight="640")
    ET.SubElement(vis,"headlight",ambient=".52 .52 .52")
    w=xml.find('worldbody')
    ET.SubElement(w,'camera',name='overhead',pos='.46 0 1.25',fovy='45')
    ET.SubElement(w,'geom',type='plane',size='3 3 .1',pos='0 0 -.003',rgba='.09 .13 .2 1')
    ET.SubElement(w,'geom',type='box',size='.28 .47 .06',pos='.51 0 .06',rgba='.23 .31 .42 1')
    for point,color in [(start,'.22 .59 .88 1'),(goal,'.12 .84 .58 1')]:
        ET.SubElement(w,'geom',type='box',size='.079 .079 .0003',pos=f'{point[0]} {point[1]} .1202',rgba=color,contype='0',conaffinity='0')
    box=ET.SubElement(w,'body',name='cargo',pos=' '.join(map(str,start)))
    ET.SubElement(box,'freejoint')
    ET.SubElement(box,'geom',name='parcel',type='box',size='.03 .03 .03',mass='.085',rgba='1 .64 .035 1',solref='.006 1',condim='4')
    ball=ET.SubElement(w,'body',name='moving',mocap='true',pos='.18 0 .34')
    ET.SubElement(ball,'geom',type='sphere',name='ball',size=str(radius),rgba='1 .035 .055 1',contype='0',conaffinity='0')
    return mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))

def locate(m,d):
    with mj.Renderer(m,480,640) as r:
        r.update_scene(d,camera='overhead',scene_option=OPT)
        rgb=r.render().astype(float)
        r.enable_depth_rendering()
        z=r.render()
    mask=(rgb[:,:,0]>1.2*rgb[:,:,1])&(rgb[:,:,1]>1.8*rgb[:,:,2])&(rgb[:,:,1]>60)&(abs(z-1.07)<.01)
    v,u=np.where(mask)
    if len(v)<80: raise ValueError('No yellow parcel on table')
    dist=z[mask]
    f=240/np.tan(np.pi/8)
    return np.array([.46+np.median((u-319.5)*dist/f),np.median((239.5-v)*dist/f),1.25-np.median(dist)-.03])

def ik(m,d,q,p):
    J=np.zeros((6,m.nv))
    h=m.body('hand').id
    for _ in range(80):
        d.qpos[:7]=q
        mj.mj_fwdPosition(m,d)
        rot=Rotation.from_matrix(np.diag([1,-1,-1])@d.xmat[h].reshape(3,3).T)
        e=np.r_[p+[0,0,.103]-d.xpos[h],rot.as_rotvec()]
        if np.linalg.norm(e)<1e-6:return q
        mj.mj_jacBody(m,d,J[:3],J[3:],h)
        j=J[:,:7]
        q=np.clip(q+np.clip(j.T@np.linalg.solve(j@j.T+1e-5*np.eye(6),e),-.12,.12),*m.jnt_range[:7].T)
    raise ValueError((p,q,e))

def smooth(x):
    x=np.clip(x,0,1)
    return x**3*(10-15*x+6*x*x)

def route(t,start,lift):
    p=start.copy()
    p[2]+=.19*(1-smooth(t/1.1))
    if t>=1.6: p[2]+=(UP-start[2])*smooth((t-1.6)/.9)
    if t>=2.5:
        u=(t-2.5)/2
        p+=(B-np.r_[start[:2],B[2]])*smooth(u)
        p[2]+=lift*np.sin(np.pi*np.clip(u,0,1))**4
    p[2]+=(B[2]+.004-UP)*smooth((t-4.5)/1)
    p[2]+=.19*smooth((t-6)/.95)
    return p

def ball(t,speed):
    return np.array([max(.18,.46+speed*(t-3.5)),0.,UP])

def choose(obs,start):
    times=np.arange(2.1,2.501,.02)
    fit=np.polyfit(times-2.5,obs,1)
    future=np.arange(2.5,4.501,.01)
    centers=fit[1]+(future-2.5)[:,None]*fit[0]
    for lift in [0,.12,.18,.23]:
        path=np.array([route(t,start,lift) for t in future])
        # Conservative envelope for the parcel. Audit arm and parcel separately in rollout.
        if np.min(np.linalg.norm(path-centers,axis=1))>.055+.03*np.sqrt(3)+.045:
            return lift
    raise ValueError('No transport route')

def run(m,avoid,speed=.18):
    d=mj.MjData(m)
    scratch=mj.MjData(m)
    q=np.array([0.,-.5,0.,-2.,0.,1.5,.785])
    d.qpos[:7]=q
    d.qpos[7:9]=.04
    mj.mj_forward(m,d)
    start=locate(m,d)
    print('camera',start)
    d.qpos[:7]=ik(m,scratch,q,route(0,start,0))
    mj.mj_forward(m,d)
    times=np.arange(3601)*.002
    obs=[]
    records=[]
    cargo=m.geom('parcel').id
    sphere=m.geom('ball').id
    ids=list(np.flatnonzero(m.geom_group==3))+[cargo]
    fingers={m.body(k).id for k in ['left_finger','right_finger']}
    lift=0
    for n,t in enumerate(times):
        d.mocap_pos[0]=ball(t,speed)
        if 1050<=n<=1250 and n%10==0:obs.append(d.mocap_pos[0].copy())
        if n in (0,1250):
            if n and avoid:lift=choose(obs,start)
            knots=np.linspace(t,7.2 if n else 2.5,236 if n else 126)
            q=d.qpos[:7].copy() if n==0 else ref(t)
            qs=[]
            for x in knots:
                q=ik(m,scratch,q,route(x,start,lift))
                qs.append(q)
            ref=CubicSpline(knots,qs,bc_type='clamped')
        mj.mj_forward(m,d)
        gap=min(mj.mj_geomDistance(m,d,int(i),sphere,3,None) for i in ids)
        touched={int(m.geom_bodyid[g]) for c in d.contact if cargo in c.geom for g in c.geom}
        records.append(np.r_[t,d.qpos,d.mocap_pos[0],gap,len(fingers&touched)])
        kp=m.actuator_gainprm[:7,0]
        d.ctrl[:7]=ref(t)+.1*ref(t,1)+d.qfrc_bias[:7]/kp
        d.ctrl[7]=255*(1-smooth((t-1.15)/.32)+smooth((t-5.55)/.32))
        mj.mj_step(m,d)
    data=np.array(records)
    err=np.linalg.norm(data[-1,10:13]-B)
    carry=data[1250:2251]
    info=dict(lift_m=lift,carry_gap_mm=carry[:,-2].min()*1000,min_gap_mm=data[:,-2].min()*1000,placement_mm=err*1000,
              min_height_m=carry[:,12].min(),both_fingers_fraction=np.mean(carry[:,-1]==2),
              released=bool(data[-1,-1]==0),settled_mm=np.ptp(data[-100:,10:13],axis=0).max()*1000)
    info['passed']=bool(info['min_gap_mm']>15 and err<.015 and info['min_height_m']>.28 and info['both_fingers_fraction']>.95 and info['released'] and info['settled_mm']<1)
    print(info,flush=True)
    return data,info

if __name__=='__main__':
    m=model()
    report={}
    for name,avoid in [('direct',False),('detour',True)]:
        data,report[name]=run(m,avoid)
        np.save(OUT/(name+'.npy'),data)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))

