import importlib.util
from pathlib import Path
import unittest
import numpy as np

ASSETS=all(Path(p).exists() for p in ('vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml','vendor/mujoco_menagerie/robotiq_2f85/2f85.xml'))


@unittest.skipUnless(ASSETS and importlib.util.find_spec('mujoco'),'Requires MuJoCo and model assets')
class CircularSortingTests(unittest.TestCase):
    def test_true_circular_table_and_blocks_in_all_octants(self):
        import mujoco
        from ur5e_portfolio.circular_sorting import circular_scene,TABLE_RADIUS
        m,layout=circular_scene(blocks=16)
        self.assertEqual(int(m.geom('work_table').type[0]),int(mujoco.mjtGeom.mjGEOM_CYLINDER))
        self.assertAlmostEqual(m.geom('work_table').size[0],TABLE_RADIUS)
        self.assertAlmostEqual(m.body('base').pos[2],.18)
        angles=np.mod([np.arctan2(i['initial_xy_m'][1],i['initial_xy_m'][0]) for i in layout],2*np.pi)
        self.assertEqual(set(np.floor(np.array(angles)/(np.pi/4)).astype(int)),set(range(8)))
        self.assertEqual(m.neq,3)
        for i in range(8):self.assertNotEqual(layout[i]['color'],layout[i+8]['color'])

    def test_translated_fk_matches_actual_tcp(self):
        import mujoco
        from ur5e_portfolio.circular_sorting import circular_scene,BASE_TRANSLATION
        from ur5e_portfolio.color_sorting import CartesianServo
        m,_=circular_scene();d=mujoco.MjData(m);servo=CartesianServo(m,d,BASE_TRANSLATION)
        for angle in (-1.,0.,1.):
            q=servo.command.copy();q[0]+=angle;d.qpos[servo.arm.qpos]=q;mujoco.mj_forward(m,d)
            np.testing.assert_allclose(servo.pose(d)[0],d.site('gripper/pinch').xpos,atol=1e-12)

    def test_annular_segments_clear_the_centre(self):
        from ur5e_portfolio.circular_sorting import annular_route
        for a in np.arange(0,2*np.pi,.6):
            for b in np.arange(0,2*np.pi,.7):
                start=np.array([.48*np.cos(a),.48*np.sin(a),.22])
                goal=np.array([.65*np.cos(b),.65*np.sin(b),.52])
                points=[start]+annular_route(start,goal)
                for x,y in zip(points[:-1],points[1:]):
                    samples=x+np.linspace(0,1,11)[:,None]*(y-x)
                    self.assertGreater(np.min(np.linalg.norm(samples[:,:2],axis=1)),.47)

    def test_all_source_and_highest_goal_poses_reachable(self):
        from ur5e_portfolio.circular_sorting import reachability_check
        reports=reachability_check(blocks=16)
        self.assertEqual(len(reports),20)
        self.assertTrue(all(r['reachable'] for r in reports),reports)

    def test_round_camera_observes_all_quadrants(self):
        import mujoco
        from ur5e_portfolio.circular_sorting import circular_scene,CircularPolicy
        m,layout=circular_scene();d=mujoco.MjData(m);policy=CircularPolicy(m,d,8)
        found=policy.observe(d)
        quadrants={(p.center_m[0]>0,p.center_m[1]>0) for p in found}
        self.assertEqual(len(quadrants),4)
        self.assertTrue(all(.42<np.linalg.norm(p.center_m[:2])<.55 for p in found))

    def test_full_circle_sorting_is_physically_stable(self):
        import tempfile
        from ur5e_portfolio.circular_sorting import run
        with tempfile.TemporaryDirectory() as tmp:
            report=run(seed=0,blocks=8,output=tmp,verbose=False)
        self.assertTrue(report['success'],report['failure'])
        self.assertEqual(report['counts'],[2,2,2,2])
        self.assertEqual(report['moves'],8)
        self.assertGreaterEqual(report['stable_final_s'],2)
        self.assertFalse(any(report['contacts'].values()))
        self.assertGreater(report['minimum_tcp_radius_m'],.30)
        angles=[np.arctan2(d['source_m'][1],d['source_m'][0])%(2*np.pi) for d in report['decisions']]
        self.assertEqual(set(np.floor(np.array(angles)/(np.pi/4)).astype(int)),set(range(8)))
