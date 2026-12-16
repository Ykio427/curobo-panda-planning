"""Render a recorded phase1 crossing, keeping solver and scene provenance."""
from transfer import model, OPT, mj, np, json, Path
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as io
import sys

folder = Path(sys.argv[1])
report = json.loads((folder/'report.json').read_text(encoding='utf-8-sig'))
row = report['runs'][0]
ev = row['events'][0]
backend = report['summary']['backend']
assert row['kind']=='cross' and row['seed']==0 and row['success']
data = np.load(folder/'cross_0.npy', allow_pickle=False)
assert data.shape[1]==22 and np.all(np.diff(data[:,0])>0)
assert abs(data[:,20].min()*1000-row['min_gap_mm'])<.01
assert abs(np.linalg.norm(data[-1,10:13]-row['goal'])*1000-row['error_mm'])<.01
m = model(row['start'],row['goal'],row['radius_m'])
d = mj.MjData(m)
cam = mj.MjvCamera()
cam.lookat[:] = [.27,0,.44]
cam.distance,cam.azimuth,cam.elevation = 1.43,164,-19
face = next(p for p in ['C:/Windows/Fonts/msyhbd.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'] if Path(p).exists())
fonts = {i:ImageFont.truetype(face,i) for i in (16,18,20,24,28)}
mint,grey,white = '#56eac1','#a0b6cb','#f3f7ff'
resume = ev['resume_s']
start = np.searchsorted(data[:,0],2.5)
end = np.searchsorted(data[:,0],resume+2.2)
def point(a):
    return (int(1118+410*a[11]),int(435-410*a[12]))
def draw(a,i,img):
    t = a[0]
    frame = Image.new('RGB',(1280,720),'#0b1728')
    frame.paste(Image.fromarray(img),(0,66))
    pen = ImageDraw.Draw(frame)
    def label(x,y,value,size=18,color=white,anchor='lm'):
        pen.text((x,y),value,font=fonts[size],fill=color,anchor=anchor)
    stage = ('01   从蓝区抓取方块' if t<2.5 else '02   带载向目标移动' if t<row['appear_s'] else
             '03   红球横穿，检查原路线' if t<ev['stop_s'] else '04   制动，保持夹持' if t<ev['submit_s'] else
             '05   重新规划与复查' if t<resume else '06   恢复搬运，绕开红球' if t<resume+2.2 else
             '07   下放方块' if t<resume+3.25 else '08   松开夹爪，完成放置')
    label(24,32,stage,28,mint)
    label(1252,33,'PANDA    /    '+backend+'    +    MuJoCo',20,white,'rm')
    label(980,100,'方块轨迹   ·   侧视投影',20)
    for k in range(1,7):
        y=435-41*k
        pen.line((972,y,1268,y),'#20354c')
    for x in range(point(data[start])[0],point(data[end])[0],14):
        y=point(data[start])[1]
        pen.line((x,y,x+7,y),grey,3)
    if t>=ev['stop_s']:
        x,y=int(1118+a[18]*410),int(435-a[19]*410)
        r=int(410*row['radius_m'])
        pen.ellipse((x-r,y-r,x+r,y+r),outline='#ff6674',width=3)
    if i>start:
        pen.line([point(b) for b in data[start:i+1:4]],mint,4)
    x,y=point(a)
    pen.rectangle((x-8,y-8,x+8,y+8),'#ffd153')
    label(978,426,'- -  原定直行示意',16,grey)
    label(978,454,'━━  方块实际轨迹',16,mint)
    label(978,485,'○  红球横穿位置（侧视）',16,grey)
    for j,(name,val) in enumerate([
        ('当前间隙',f'{a[20]*1000:.1f} mm' if t>=row['appear_s'] else '—'),
        ('GPU 更新与求解',f"{ev['gpu_update_solve_ms']:.1f} ms" if t>=resume and 'gpu_update_solve_ms' in ev else '—'),
        ('后台总耗时',f"{ev['worker_ms']:.1f} ms" if t>=resume else '—'),
        ('放置误差',f"{row['error_mm']:.2f} mm" if i+10>=len(data) else '—')]):
        label(978,526+j*39,name,18,grey)
        label(1252,526+j*39,val,20,white,'rm')
    label(22,691,f'仿真时间   {t:.2f} s     /     0.5 倍速',18)
    label(1250,691,'间隙取机械臂及方块到红球的最小采样距离',16,grey,'rm')
    pen.rectangle((0,716,1280*t/data[-1,0],719),mint)
    return frame

with mj.Renderer(m,600,960) as renderer, io.get_writer(str(folder/'crossing.mp4'),fps=25,codec='libx264',quality=8) as writer:
    for i in range(0,len(data),10):
        a=data[i]
        d.qpos[:]=a[1:17]
        d.mocap_pos[0]=a[17:20]
        mj.mj_forward(m,d)
        renderer.update_scene(d,camera=cam,scene_option=OPT)
        frame=draw(a,i,renderer.render())
        if abs(a[0]-resume-1.14)<.01001:
            frame.save(folder/'crossing.png')
        writer.append_data(np.asarray(frame))
    for _ in range(45):
        writer.append_data(np.asarray(frame))
print(backend,folder/'crossing.mp4')
