import unittest
import numpy as np
from run_joint_safety import Audit, Tracker, STEP, REF, reference, schedule


class SafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = Audit()
        cls.duration, f = reference(REF)
        cls.f = staticmethod(f)

    def test_links_and_welds(self):
        a = self.a
        self.assertTrue({f"link{i}" for i in range(8)} <= {a.names[i] for i in a.ids})
        self.assertFalse(any({a.names[i],a.names[j]} == {"hand","link7"} for i,j in a.pairs))

    def test_elbow(self):
        q = self.f(0)[0]
        self.a.world(q,[1,1,1])
        center = self.a.d.geom_xpos[next(i for i in self.a.ids if self.a.names[i]=="link3")].copy()
        gap, link = self.a.world(q,center)
        self.assertLess(gap,0)
        self.assertIn(link,("link3","link4","link2"))
        self.assertGreater(np.linalg.norm(center-self.a.d.body("hand").xpos),.25)

    def test_pruning(self):
        for t in np.linspace(0,self.duration,13):
            self.a.world(self.f(t)[0],[1,1,1])
            brute = min(self.a.distance(i,j) for i,j in self.a.pairs)
            self.assertAlmostEqual(brute,self.a.self_min()[0],places=8)

    def test_tracker(self):
        v=np.array([.34,-.45,.07])
        tr=Tracker(np.zeros(3))
        for i in range(1,51):
            tr.update(i*STEP*v)
        np.testing.assert_allclose(tr.x[3:],v,atol=.001)

    def test_clear_passage(self):
        h,ref,stops=schedule(self.a,self.f,self.duration,np.tile([2.,2.,2.],(301,1)),"predict")
        self.assertEqual(stops,0)
        self.assertAlmostEqual(h[-1,0],self.duration)
        np.testing.assert_allclose(ref(1.23)[0],self.f(1.23)[0])

    def test_causal(self):
        z=np.tile([2.,2.,2.],(60,1))
        h,_,_=schedule(self.a,self.f,self.duration,z,"predict")
        z[32:]=[.2,.1,.65]
        other,_,_=schedule(self.a,self.f,self.duration,z,"predict")
        np.testing.assert_allclose(h[:32],other[:32])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.a.trace([0],[np.full(7,np.nan)],[[0,0,0]])


if __name__ == "__main__":
    unittest.main()
