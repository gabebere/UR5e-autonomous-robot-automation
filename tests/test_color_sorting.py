import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_ASSETS=all(Path(p).exists() for p in ('vendor/mujoco_menagerie/universal_robots_ur5e/scene.xml',
                                        'vendor/mujoco_menagerie/robotiq_2f85/2f85.xml'))


@unittest.skipUnless(HAS_ASSETS and importlib.util.find_spec('mujoco'),'Requires MuJoCo and arm/gripper models')
class ColorSortingPhysicsTests(unittest.TestCase):
    def test_eight_blocks_are_physically_supported_in_four_stable_stacks(self):
        from ur5e_portfolio.color_sorting import run
        with tempfile.TemporaryDirectory() as tmp:
            report=run(seed=0,output=tmp,verbose=False)
        self.assertTrue(report['success'],report['failure'])
        self.assertEqual(report['counts'],[2,2,2,2])
        self.assertEqual(report['moves'],8)
        self.assertGreaterEqual(report['stable_final_s'],2)
        self.assertTrue(all(i['supported'] and i['quiet'] and i['correct'] for i in report['items']))
        self.assertEqual(report['unexpected_robot_table_contacts'],0)
        self.assertEqual(report['unexpected_robot_block_contacts'],0)

    def test_evaluator_rejects_unsorted_initial_scene(self):
        import mujoco
        from ur5e_portfolio.color_sorting import sorting_scene,evaluate,CartesianServo
        m,layout=sorting_scene();d=mujoco.MjData(m);CartesianServo(m,d)
        self.assertFalse(evaluate(m,d,layout)[0])
        self.assertEqual(m.neq,3) # Only internal gripper linkage equalities.

    def test_mixed_scene_has_hidden_blocks_and_balanced_inventory(self):
        import mujoco
        from collections import Counter
        from ur5e_portfolio.color_sorting import sorting_scene,CartesianServo
        from ur5e_portfolio.color_vision import RayCamera,detect_blocks
        m,layout=sorting_scene(arrangement='mixed');d=mujoco.MjData(m);CartesianServo(m,d)
        self.assertEqual(len(layout),12)
        self.assertEqual(sorted(Counter(i['color'] for i in layout).values()),[3,3,3,3])
        for i in range(4):
            self.assertNotEqual(layout[i+4]['color'],layout[i+8]['color'])
        # At initialization only eight top faces exist in the image: four loose
        # blocks plus four mixed-stack tops. Hidden labels do not enter detection.
        camera=RayCamera(m);rgb,depth=camera.capture(d)
        self.assertLessEqual(len(detect_blocks(rgb,depth,camera)),8)

    def test_floor_anchor_selection_ignores_stacked_tops(self):
        import numpy as np
        from ur5e_portfolio.color_sorting import choose_existing_anchors
        from ur5e_portfolio.color_vision import Detection
        floor=[Detection(c,(c*.10,.49,.20),100) for c in range(4)]
        stacked=[Detection(c,(0,.30,.24),100) for c in range(4)]
        anchors=choose_existing_anchors(stacked+floor,np.array([0,.30,.39]))
        np.testing.assert_allclose(anchors,np.array([[c*.10,.49] for c in range(4)]))
        self.assertIsNone(choose_existing_anchors(stacked,np.zeros(3)))

    def test_reusing_floor_anchors_reduces_physical_relocations(self):
        from ur5e_portfolio.color_sorting import run
        with tempfile.TemporaryDirectory() as tmp:
            report=run(seed=0,output=tmp,verbose=False,destinations='existing')
        self.assertTrue(report['success'],report['failure'])
        self.assertEqual(report['kept_in_place'],4)
        self.assertEqual(report['moves'],4)
        self.assertEqual(report['counts'],[2,2,2,2])

    def test_cluttered_scene_requires_exposing_floor_bases(self):
        import mujoco
        from collections import Counter
        from ur5e_portfolio.color_sorting import sorting_scene,CartesianServo,choose_existing_anchors
        from ur5e_portfolio.color_vision import RayCamera,detect_blocks
        m,layout=sorting_scene(arrangement='cluttered');d=mujoco.MjData(m);servo=CartesianServo(m,d)
        self.assertEqual(len(layout),16)
        self.assertEqual(sorted(Counter(i['color'] for i in layout).values()),[4,4,4,4])
        for i in range(8):self.assertNotEqual(layout[i]['color'],layout[i+8]['color'])
        camera=RayCamera(m);rgb,depth=camera.capture(d)
        detections=detect_blocks(rgb,depth,camera)
        self.assertIsNone(choose_existing_anchors(detections,servo.pose(d)[0]))

    def test_buffer_preparation_then_four_level_physical_stacks(self):
        from ur5e_portfolio.color_sorting import run
        with tempfile.TemporaryDirectory() as tmp:
            report=run(seed=0,output=tmp,verbose=False,arrangement='cluttered',
                       destinations='existing',observation='local')
        self.assertTrue(report['success'],report['failure'])
        self.assertEqual(report['buffer_moves'],4)
        self.assertEqual(report['counts'],[4,4,4,4])
        self.assertEqual(report['moves'],16)
        self.assertTrue(all(i['supported'] and i['quiet'] for i in report['items']))

    def test_local_occlusion_falls_back_before_rejecting_placement(self):
        import mujoco
        from unittest.mock import patch
        from ur5e_portfolio.color_sorting import sorting_scene,SortingPolicy
        m,layout=sorting_scene();d=mujoco.MjData(m)
        policy=SortingPolicy(m,d,len(layout),'fixed','local')
        policy.state='OBSERVE';policy.started=0;d.time=1
        policy.local_view=True;policy.pending=(0,.20);policy.place=[-.2,.34,.20]
        with patch.object(policy,'observe',return_value=[]):
            policy.task_tick(m,d)
            self.assertEqual(policy.state,'PARK')
            self.assertEqual(policy.view_fallbacks,1)
            self.assertEqual(policy.counts.sum(),0)
            self.assertIsNotNone(policy.pending)
            policy.state='OBSERVE';policy.started=1;d.time=2
            policy.task_tick(m,d)
            self.assertEqual(policy.state,'FAILED')
            self.assertEqual(policy.failure,'placement_not_visually_verified')
