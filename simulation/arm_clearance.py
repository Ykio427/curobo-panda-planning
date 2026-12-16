"""Offline signed distance audit for the Panda collision geometry (metres)."""
from pathlib import Path
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model/panda.xml"
RADIUS = .035
MARGIN = .015


class Audit:
    def __init__(self):
        import xml.etree.ElementTree as ET
        xml = ET.parse(MODEL)
        xml.find("compiler").set("meshdir", (MODEL.parent/"assets").as_posix())
        body = ET.SubElement(xml.find("worldbody"), "body", name="audit_obstacle", mocap="true")
        ET.SubElement(body, "geom", name="probe", type="sphere", size=str(RADIUS),
                      contype="0", conaffinity="0")
        self.m = m = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
        self.d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, self.d, 0)
        self.probe = m.geom("probe").id
        self.ids = np.flatnonzero(m.geom_group == 3)
        self.names = [m.body(int(i)).name for i in m.geom_bodyid]
        self.arm = [int(m.joint(f"joint{i}").qposadr[0]) for i in range(1, 8)]
        self.limits = np.array([m.joint(f"joint{i}").range for i in range(1, 8)])
        assert self.arm == list(range(7)) and m.nq == 9
        self.pairs = []
        for i in self.ids:
            for j in self.ids[self.ids > i]:
                a, b = m.body_weldid[m.geom_bodyid[[i, j]]]
                # Treat the base as a link, excluding its immediate neighbour.
                if a == b or m.body_weldid[m.body_parentid[b]] == a or m.body_weldid[m.body_parentid[a]] == b:
                    continue
                self.pairs.append((int(i), int(j)))
        self.i, self.j = np.array(self.pairs).T
        self.radius_sum = m.geom_rbound[self.i] + m.geom_rbound[self.j]

    def set_pose(self, q, center):
        d = self.d
        if len(q) == 7:
            d.qpos[self.arm] = q
            d.qpos[7:] = .04
        else:
            d.qpos[:] = q
        d.mocap_pos[0] = center
        mj.mj_fwdPosition(self.m, d)

    def distance(self, i, j):
        return mj.mj_geomDistance(self.m, self.d, int(i), int(j), 3., None)

    def world(self, q, center):
        self.set_pose(q, center)
        return min((self.distance(i, self.probe), self.names[i]) for i in self.ids)

    def self_min(self):
        # Bounding spheres only prune pairs that cannot beat the current minimum.
        x = self.d.geom_xpos
        lower = np.linalg.norm(x[self.i] - x[self.j], axis=1) - self.radius_sum
        best = (float("inf"), "")
        for k in np.argsort(lower):
            if best[0] >= 0 and lower[k] > best[0]:
                break
            i, j = self.pairs[k]
            best = min(best, (self.distance(i, j), self.names[i]+"/"+self.names[j]))
        return best

    def trace(self, times, poses, centers):
        if len(times) == 0 or not (len(times) == len(poses) == len(centers)):
            raise ValueError("Mismatched or empty samples")
        if not all(np.isfinite(v).all() for v in (times, poses, centers)):
            raise ValueError("Nonfinite input")
        rows = []
        for t, q, c in zip(times, poses, centers):
            gap, link = self.world(q, c)
            own, pair = self.self_min()
            rows.append((float(t), gap, link, own, pair))
        w = min(rows, key=lambda r:r[1])
        s = min(rows, key=lambda r:r[3])
        q = np.asarray(poses)[:, :7]
        return dict(world_mm=w[1]*1000, link=w[2], worst_s=w[0],
                    self_mm=s[3]*1000, pair=s[4], self_worst_s=s[0],
                    contact=bool(w[1] <= 0 or s[3] <= 0),
                    limit_violation=bool(np.any((q < self.limits[:,0]) | (q > self.limits[:,1]))),
                    below_world_margin_samples=sum(r[1] < MARGIN for r in rows)), rows
