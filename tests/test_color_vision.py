import colorsys
import importlib.util
import unittest
import numpy as np
from ur5e_portfolio.color_vision import classify_pixels, shade, RayCamera, detect_blocks


class ColorPerceptionTests(unittest.TestCase):
    def test_shades_keep_their_color_across_brightness(self):
        rng=np.random.default_rng(12)
        for color in range(4):
            samples=np.array([shade(color,rng) for _ in range(100)])
            for exposure in (.5,.9,1.):
                np.testing.assert_array_equal(classify_pixels(samples*exposure),color)

    def test_unknown_hues_and_gray_are_not_blocks(self):
        samples=np.array([[.4,.4,.4],[0,0,0],colorsys.hsv_to_rgb(.83,.9,.8)])
        np.testing.assert_array_equal(classify_pixels(samples),[-1,-1,-1])

    def test_optical_depth_unprojects_to_correct_world_plane(self):
        camera=RayCamera(None,width=80,height=60)
        points=camera.points(np.full((60,80),.78))
        np.testing.assert_allclose(points[:,:,2],.22,atol=1e-12)
        self.assertGreater(points[0,0,1],points[-1,0,1])
        self.assertLess(points[0,0,0],points[0,-1,0])


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'Requires MuJoCo')
class RayCameraTests(unittest.TestCase):
    def scene(self,occluded=False):
        import mujoco
        xml='''<mujoco><worldbody>
        <geom type="box" pos="0 .46 .09" size=".2 .2 .09" rgba=".3 .3 .3 1"/>
        <body pos="0 .46 .20"><geom type="box" size=".018 .018 .02" rgba=".9 .1 .1 1"/></body>
        <body pos="0 .46 .24"><geom type="box" size=".018 .018 .02" rgba=".1 .1 .9 1"/></body>
        '''+('''<geom type="box" pos="0 .46 .29" size=".04 .04 .01" rgba=".4 .4 .4 1"/>''' if occluded else '')+'''</worldbody></mujoco>'''
        model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        return model,data

    def test_only_exposed_top_block_is_detected(self):
        m,d=self.scene();camera=RayCamera(m);rgb,depth=camera.capture(d)
        detections=detect_blocks(rgb,depth,camera)
        self.assertEqual(len(detections),1)
        self.assertEqual(detections[0].color,3)
        np.testing.assert_allclose(detections[0].center_m,[0,.46,.24],atol=.002)
        # Classification follows pixels, not model colors/hidden object labels.
        rgb[:]=[.8,.05,.05]
        changed=detect_blocks(rgb,depth,camera)
        self.assertEqual(changed[0].color,0)

    def test_gray_occluder_hides_both_blocks(self):
        m,d=self.scene(True);camera=RayCamera(m);rgb,depth=camera.capture(d)
        self.assertEqual(detect_blocks(rgb,depth,camera),[])

    def test_same_color_stack_keeps_top_height(self):
        import mujoco
        m,d=self.scene()
        m.geom_rgba[2,:3]=[.9,.1,.1]
        mujoco.mj_forward(m,d)
        camera=RayCamera(m);rgb,depth=camera.capture(d)
        detections=detect_blocks(rgb,depth,camera)
        self.assertEqual(len(detections),1)
        self.assertEqual(detections[0].color,0)
        self.assertAlmostEqual(detections[0].center_m[2],.24,places=5)
