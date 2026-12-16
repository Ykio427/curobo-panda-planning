import unittest
import numpy as np
from predictive_spatial import BASE,GOAL,DURATION,Spatial,bridge,scene,Audit
from spatial_gpu import swept_box


class TestSpatial(unittest.TestCase):
    def test_endpoints(self):
        t=.4
        q,dq,_=BASE(t)
        for seed in [None,np.linspace(q,GOAL,20)]:
            path=bridge(t,q,dq,np.ones(7)*.1,BASE,seed,.38)
            for got,want in [(path(t),q),(path(t,1),dq),(path(DURATION),GOAL),
                             (path(DURATION,1),np.zeros(7))]:
                np.testing.assert_allclose(got,want,atol=1e-8)

    def test_moving_start(self):
        q,dq,_=BASE(.4)
        path=bridge(.4,q,dq,np.zeros(7),BASE,np.linspace(q,GOAL,62))
        self.assertLess(abs(path(path.x,2)).max(),15.)
        np.testing.assert_allclose(path(.4,1),dq,atol=1e-9)

    def test_second_seed(self):
        def fake(q,g,c,k,mode):
            if mode=="swept":
                return None,dict(gpu_status="TEST_BLOCKED")
            return np.linspace(q,g,62),dict(gpu_status="TEST_SEED")
        _,obs=scene(0,False)
        policy=Spatial(Audit(),obs,fake)
        policy(.4,*BASE(.4)[:2])
        event=policy.events[0]
        self.assertEqual(event["accepted_mode"],"static_seed")
        self.assertGreaterEqual(event["new_min_mm"],35)
        self.assertEqual(event["attempts"],sum(event["reject_counts"].values())+1)

    def test_reject_unsafe_seed(self):
        _,obs=scene(0,False)
        policy=Spatial(Audit(),obs,lambda *args:(np.full((62,7),20.),dict(gpu_status="SUCCESS")))
        policy(.4,*BASE(.4)[:2])
        self.assertTrue(policy.failed)
        event=policy.events[0]
        self.assertEqual(event["attempts"],event["reject_counts"]["joint_limits"])

    def test_envelope(self):
        centers=np.arange(30).reshape(10,3)*.01
        for k in (0,4,9):
            box=swept_box(centers,k)
            delta=np.abs(centers[max(0,k-3):k+4]-box["pose"][:3])
            self.assertTrue(np.all(delta+.035<=np.array(box["dims"])/2))

    def test_failure_holds(self):
        _,obs=scene(0,False)
        policy=Spatial(Audit(),obs,lambda *args:(None,dict(gpu_status="NO_PLAN")))
        q,dq,_=BASE(.4)
        target=policy(.4,q,dq)
        self.assertTrue(policy.failed)
        np.testing.assert_allclose(target[0],q)
        np.testing.assert_allclose(policy(.5,q,dq)[1],0)

    def test_future_unseen(self):
        _,obs=scene(0,False)
        second=obs.copy()
        second[21:]=500
        q,dq,_=BASE(.4)
        plans=[]
        for z in (obs,second):
            p=Spatial(Audit(),z)
            p(.4,q,dq)
            self.assertIsNotNone(p.path)
            plans.append(p.path(1.2))
        np.testing.assert_allclose(*plans)


if __name__=="__main__":
    unittest.main()
