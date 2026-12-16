"""cuRobo 0.7.8 proposal backend. The caller validates retimed trajectories."""
from time import perf_counter
import numpy as np


def swept_box(centers, k, padding=.045):
    # Conservative local envelope at the predicted closest encounter.
    span = centers[max(0,k-3):k+4]
    lo,hi = span.min(axis=0)-padding,span.max(axis=0)+padding
    return {"pose":[*((lo+hi)/2).tolist(),1.,0.,0.,0.],"dims":(hi-lo).tolist()}


class CuroboRoute:
    def __init__(self):
        import torch
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.types.base import TensorDeviceType
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device in this job")
        self.device=TensorDeviceType(device=torch.device("cuda:0"))
        cfg=MotionGenConfig.load_from_robot_config("franka.yml",
            {"cuboid":{"prediction":{"pose":[3.,3.,3.,1.,0.,0.,0.],"dims":[.1]*3}}},
            self.device,collision_checker_type=CollisionCheckerType.PRIMITIVE,
            collision_cache={"obb":16,"mesh":8},use_cuda_graph=True,
            interpolation_dt=.02,interpolation_steps=10000)
        self.planner=MotionGen(cfg)
        self.planner.warmup(enable_graph=True,warmup_js_trajopt=True)
        torch.cuda.synchronize()
        print("GPU:",torch.cuda.get_device_name(0),flush=True)

    def __call__(self,q,goal,centers,k,mode="swept",padding=.045):
        import torch
        from curobo.geom.types import WorldConfig
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
        def state(v):
            return JointState.from_position(self.device.to_device(v.tolist()).reshape(1,7),
                joint_names=[f"panda_joint{i}" for i in range(1,8)])
        if mode not in ("swept","static_seed"):
            raise ValueError(mode)
        # A spatial envelope can occupy the start or goal at the wrong time.
        # The second call only supplies a seed. Never execute it unvalidated.
        box=swept_box(centers,k,padding) if mode=="swept" else {
            "pose":[3.,3.,3.,1.,0.,0.,0.],"dims":[.1]*3}
        torch.cuda.synchronize()
        begin=perf_counter()
        self.planner.update_world(WorldConfig.from_dict({"cuboid":{"prediction":box}}))
        res=self.planner.plan_single_js(state(q),state(goal),
              MotionGenPlanConfig(max_attempts=6,timeout=4.0,enable_graph=True))
        torch.cuda.synchronize()
        ok=bool(res.success.item())
        info=dict(gpu_status="SUCCESS" if ok else str(res.status),
                  gpu_update_solve_ms=(perf_counter()-begin)*1000, predicted_box=box)
        if not ok:
            return None,info
        path=res.get_interpolated_plan().position.detach().cpu().numpy().copy()
        if path.ndim!=2 or path.shape[1]!=7 or len(path)<2 or not np.isfinite(path).all():
            info["gpu_status"]="INVALID_OUTPUT"
            return None,info
        return path,info
