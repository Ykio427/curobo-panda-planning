"""Regenerate scene zero and render the two tracked motions at matching times."""
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
import mujoco as mj
import numpy as np
from run_joint_safety import Audit, ROOT, MODEL, REF, reference, simulate, schedule, STEP

out = ROOT / "results_spatial"
a = Audit()
duration, sample = reference(REF)
runs = [simulate(MODEL,"computed_torque","nominal",duration,sample,hold_duration=.5),
        dict(np.load(out/"main_00.npz"))]
cam = mj.MjvCamera()
cam.lookat[:] = [.075,.04,.49]
cam.distance, cam.azimuth, cam.elevation = 1.47, 117, -21
a.m.geom_rgba[a.probe] = [1,.25,.04,1]
a.m.vis.headlight.ambient[:]=[.52,.52,.52]
opt = mj.MjvOption()
opt.geomgroup[3] = 0
big = ImageFont.load_default(size=22)
small = ImageFont.load_default(size=17)
colors = ["#ff987c","#5ce2c1"]
mins = [np.inf,np.inf]
with mj.Renderer(a.m,height=432,width=640) as renderer, imageio.get_writer(
        out/"spatial.mp4",fps=24,codec="libx264",pixelformat="yuv420p") as video:
    for n,t in enumerate(np.arange(0,runs[1]["time"][-1],.5/24)):
        frame = Image.new("RGB",(1280,560),"#112238")
        draw = ImageDraw.Draw(frame)
        for i,run in enumerate(runs):
            k = min(int(round(t/.002)),len(run["time"])-1)
            gap, link = a.world(run["qpos"][k],runs[1]["centers"][k])
            mins[i] = min(mins[i],gap)
            renderer.update_scene(a.d,camera=cam,scene_option=opt)
            frame.paste(Image.fromarray(renderer.render()),(640*i,70))
            left = 640*i+22
            draw.text((left,10),["Fixed timing","Predictive spatial detour"][i],font=big,fill=colors[i])
            draw.text((left,40),f"Scene 00    /    {t:.2f} s    /    0.5x speed    /    virtual obstacle",font=small,fill="white")
            draw.text((left,518),f"{link}   |   gap {gap*1000:.1f} mm   |   " +
                      ("Overlap detected" if mins[i]<=0 else "No overlap so far"),font=small,
                      fill="#ff987c" if mins[i]<=0 else "white")
        if n == 56:
            frame.save(out/"spatial.png")
        video.append_data(np.asarray(frame))
