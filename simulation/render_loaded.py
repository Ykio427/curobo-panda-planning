from transfer import *
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as io
import sys

folder=Path(sys.argv[1])
report=json.loads((folder/'report.json').read_text())
row=report['runs'][0]
event=row['events'][0]
assert row['success'] and 'resume_s' in event
m=model(row['start'],row['goal'],row['radius_m'])
data=np.load(folder/'cross_0.npy')
d=mj.MjData(m)
cam=mj.MjvCamera()
cam.lookat[:]=[.27,0,.38]
cam.distance,cam.azimuth,cam.elevation=1.28,156,-19
def font(sz):
    for file in ['C:/Windows/Fonts/msyhbd.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']:
        if Path(file).exists():return ImageFont.truetype(file,sz)
    raise RuntimeError('Install Microsoft YaHei or fonts-noto-cjk')
title,label,caption=font(26),font(19),font(23)
with mj.Renderer(m,600,960) as r,io.get_writer(str(folder/'loaded.mp4'),fps=25,codec="libx264",macro_block_size=1,quality=8) as w:
    for a in data[::10]:
        t=a[0]
        d.qpos[:]=a[1:17]
        d.mocap_pos[0]=a[17:20]
        mj.mj_forward(m,d)
        r.update_scene(d,camera=cam,scene_option=OPT)
        im=Image.new('RGB',(960,768),'#0c192b')
        im.paste(Image.fromarray(r.render()),(0,76))
        pen=ImageDraw.Draw(im)
        resume=event['resume_s']
        msg=('01   从蓝区抓起方块' if t<2.5 else '02   搬运途中出现红球' if t<event['stop_s'] else
             '03   预测会相撞，停稳后重新规划' if t<resume else '04   带着方块绕过红球' if t<resume+2.2 else
             '05   在绿区放下方块并松开夹爪')
        pen.text((26,19),msg,font=title,fill='#60e7bd')
        pen.text((924,23),f"仿真时间  {t:.2f} 秒",anchor='ra',font=label,fill='white')
        text='等待移动障碍出现' if t<row['appear_s'] else f'机械臂及方块距红球  {a[-2]*100:.1f} 厘米'
        if t>resume+4:text=f"放置误差  {row['error_mm']:.2f} 毫米"
        pen.text((24,703),text,font=caption,fill='white')
        pen.text((930,707),report.get('backend',report.get('summary',{}).get('backend','CPU'))+'   /   MuJoCo   /   0.5 倍速',anchor='ra',font=label,fill='#aac2da')
        if abs(t-4.12)<.001:im.save(folder/'loaded.png')
        for _ in range(28 if abs(t-event['stop_s'])<.001 else 1):w.append_data(np.asarray(im))
