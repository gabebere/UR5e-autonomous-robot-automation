"""Physical fixture and sensing gates; not a randomized robustness benchmark."""
import tempfile
import unittest
from pathlib import Path
import mujoco
import numpy as np
from ur5e_portfolio.assembly import assembly_scene, WristSensor, run, TOP
from ur5e_portfolio.simulation import ArmMapping


class AssemblyTests(unittest.TestCase):
    def test_socket_is_empty_and_has_four_walls(self):
        m=assembly_scene();d=mujoco.MjData(m);ArmMapping.from_model(m).reset_home(m,d)
        self.assertEqual(sum((mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or '').startswith('socket_')
                             for i in range(m.ngeom)),4)
        geom=np.array([-1],dtype=np.int32)
        distance=mujoco.mj_ray(m,d,np.array([-.133998,.491999,TOP+.01]),np.array([0.,0.,-1.]),None,1,-1,geom)
        # The centre ray reaches the tabletop, not a convexified closed socket.
        self.assertAlmostEqual(distance,.07,places=5)

    def test_static_gravity_compensation_at_multiple_orientations(self):
        m=assembly_scene();d=mujoco.MjData(m);a=ArmMapping.from_model(m);s=WristSensor(m)
        for delta in (-.2,0.,.2):
            a.reset_home(m,d);d.qpos[a.qpos[4]]+=delta;d.qacc[:]=0
            mujoco.mj_inverse(m,d)
            f,t=s.read(m,d)
            np.testing.assert_allclose(f,0,atol=1e-10)
            np.testing.assert_allclose(t,0,atol=1e-10)

    def test_centered_insertion_and_offset_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            good=run(output=Path(tmp)/'center')
            bad=run(offset_mm=3,output=Path(tmp)/'offset')
        self.assertTrue(good['success']);self.assertEqual(good['policy_state'],'DONE')
        self.assertFalse(bad['success']);self.assertEqual(bad['policy_state'],'ABORT')
        self.assertLess(bad['duration_s'],25)
        self.assertGreater(bad['tip_m'][2],TOP)
        self.assertLess(bad['physics_sampled_peak_force_n'],15)

    def test_blocked_socket_never_reports_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad=run(blocked=True,output=Path(tmp))
        self.assertFalse(bad['success']);self.assertEqual(bad['policy_state'],'ABORT')


if __name__=='__main__':unittest.main()
