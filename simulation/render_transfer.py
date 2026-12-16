from transfer import *
from PIL import Image,ImageDraw,ImageFont
import imageio.v2 as io
import sys

m=model()
d=mj.MjData(m)
cam=mj.MjvCamera()
cam.lookat[:]=[.27,0,.38]
cam.distance,cam.azimuth,cam.elevation=1.28,156,-19
runs=[np.load(OUT/(k+'.npy')) for k in ('direct','detour')]
def font(sz):
    for file in ['C:/Windows/Fonts/msyhbd.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']:
        if Path(file).exists():return ImageFont.truetype(file,sz)
    raise RuntimeError('Install Microsoft YaHei or fonts-noto-cjk')
title,label,caption=font(26),font(19),font(23)
colors=['#ff9277','#60e7bd']
def frame(t,r):
    image=Image.new('RGB',(1440,744),'#0c192b')
    pen=ImageDraw.Draw(image)
    k=round(t*500)
    for j,run in enumerate(runs):
        row=run[k]
        d.qpos[:]=row[1:17]
        d.mocap_pos[0]=row[17:20]
        mj.mj_forward(m,d)
        r.update_scene(d,camera=cam,scene_option=OPT)
        x=j*720
        image.paste(Image.fromarray(r.render()),(x,78))
        pen.text((x+25,22),['原路线   /   保持高度搬运','预测绕行   /   夹着方块抬高 18 厘米'][j],font=title,fill=colors[j])
        g=row[-2]*1000
        text='与红球重叠' if g<=0 else f'当前间隙  {g/10:.1f} 厘米'
        pen.text((x+25,591),text,font=label,fill=colors[j])
        pen.text((x+690,591),f'仿真时间  {t:.2f} 秒',anchor='ra',font=label,fill='#c3d4ee')
    pen.line((720,12,720,626),fill='#394b64',width=2)
    msg=('从蓝色区域夹起黄色方块，送到绿色目标区。' if t<1.15 else
         '夹爪合拢，两根手指靠摩擦力把方块提起来。' if t<2.5 else
         '红球正朝搬运路线移动。右边提前抬高，给红球留出空间。' if t<3.38 else
         '看黄色方块。左边和红球重叠，右边从红球上方通过。' if t<3.68 else
         '红球通过后，右边的机械臂把方块降回原来的搬运高度。' if t<4.55 else
         '对准绿色目标区，放下方块，松开夹爪。' if t<6 else
         '右侧完成搬运，全程最小间隙 6.27 厘米，落点误差 2.86 毫米。')
    pen.text((720,653),msg,font=caption,anchor='mm',fill='white')
    pen.text((720,705),'PANDA    /    MuJoCo 接触仿真    ·    红球只用于测量间隙，重叠时不产生撞击力',font=label,anchor='mm',fill='#9bb0c9')
    return image
with mj.Renderer(m,492,720) as r:
    frame(3.5,r).save(OUT/'compare.png')
    if '--preview' not in sys.argv:
        with io.get_writer(str(OUT/'transfer.mp4'),fps=25,codec='libx264',quality=8,macro_block_size=1) as video:
            for i in range(361):
                a=np.asarray(frame(i/50,r))
                for _ in range({0:24,175:65,360:40}.get(i,1)):video.append_data(a)
