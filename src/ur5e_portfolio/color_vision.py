"""Calibrated pinhole RGB-D ray camera and classical color/geometry perception.

Uses collision surfaces for visibility and simple flat albedo, not OpenGL,
photorealism or a real RGB-D camera model. No geom IDs leave the camera.
"""
from dataclasses import dataclass
import colorsys
import numpy as np

COLORS = ('red', 'green', 'yellow', 'blue')
HUES = (0.0, 1/3, 1/6, 2/3)


def shade(color, rng):
    return np.array(colorsys.hsv_to_rgb((HUES[color]+rng.uniform(-.018,.018)) % 1,
                                      rng.uniform(.72,.95), rng.uniform(.65,.95)))


@dataclass(frozen=True)
class Detection:
    color: int
    center_m: tuple
    pixels: int


class RayCamera:
    """Top-down RGB-D camera. Extrinsics in world metres, depth along camera z.

    MuJoCo ray intersections form images; perception never gets ray geom IDs.
    Collision geometry approximates occlusion by robot/gripper and blocks.
    """
    def __init__(self, model, width=320, height=240, origin=None, fovy_deg=45):
        self.model = model
        self.width, self.height = width, height
        self.origin = np.array([0., .46, 1.0] if origin is None else origin,dtype=float)
        self.focal = height/(2*np.tan(np.deg2rad(fovy_deg)/2))
        v,u = np.mgrid[:height,:width]
        self.directions = np.stack(((u-(width-1)/2)/self.focal,
                                   -(v-(height-1)/2)/self.focal, -np.ones_like(u)),axis=-1).astype(float)
        self.directions /= np.linalg.norm(self.directions,axis=-1,keepdims=True)
        self.rays = self.directions.reshape(-1,3).copy()
        self.groups = np.array([1,0,0,1,1,0],dtype=np.uint8)

    def capture(self, data):
        import mujoco
        ids = np.full(len(self.rays),-1,dtype=np.int32)
        distance = np.full(len(self.rays),-1.,dtype=float)
        mujoco.mj_multiRay(self.model,data,self.origin,self.rays.reshape(-1),self.groups,
                          True,-1,ids,distance,None,len(ids),2.0)
        rgb = np.full((len(ids),3),.08)
        valid=ids>=0
        rgb[valid]=self.model.geom_rgba[ids[valid],:3]
        # Flat exposure model; no texture, shadows or sensor noise at this milestone.
        rgb=np.clip(rgb*.9,0,1).reshape(self.height,self.width,3)
        depth=np.where(valid,-distance*self.rays[:,2],np.nan).reshape(self.height,self.width)
        return rgb,depth

    def points(self, depth):
        # depth is distance along optical axis, not Euclidean ray length.
        return self.origin + self.directions * (depth / -self.directions[:,:,2])[:,:,None]

    def metadata(self):
        return dict(kind='pinhole ray RGB-D, collision geometry, flat albedo',
                    width=self.width,height=self.height,focal_pixels=self.focal,
                    origin_world_m=self.origin.tolist(),direction='world -z, image up world +y')


def classify_pixels(rgb):
    """Classical hue intervals; -1 = unknown/background. No training claimed."""
    maximum=rgb.max(axis=-1); minimum=rgb.min(axis=-1); delta=maximum-minimum
    saturation=delta/np.maximum(maximum,1e-12)
    hue=np.zeros_like(maximum)
    nonzero=delta>1e-9
    r,g,b=np.moveaxis(rgb,-1,0)
    for channel,formula in ((0,(g-b)/np.maximum(delta,1e-12)),
                            (1,2+(b-r)/np.maximum(delta,1e-12)),
                            (2,4+(r-g)/np.maximum(delta,1e-12))):
        mask=nonzero & (rgb.argmax(axis=-1)==channel)
        hue[mask]=(formula[mask]/6)%1
    labels=np.full(maximum.shape,-1,dtype=int)
    colored=(saturation>.5)&(maximum>.2)
    for i,(low,high) in enumerate(((0,.065),(.24,.43),(.10,.22),(.57,.76))):
        mask=(hue>=low)&(hue<=high)
        if i==0:mask |= hue>.94
        labels[colored&mask]=i
    return labels


def detect_blocks(rgb,depth,camera,radial_workspace=False,max_extent=.045):
    """Connected color/depth regions -> visible axis-aligned 36x36x40 mm blocks.

    Known dimensions; returns centers 20 mm below visible top surfaces.
    Occluded/undersized regions are rejected rather than hallucinated.
    """
    labels=classify_pixels(rgb)
    points=camera.points(depth)
    allowed=(np.isfinite(depth)&(points[:,:,2]>.21)&(points[:,:,2]<.39)
             &(np.abs(points[:,:,0])<.29)&(points[:,:,1]>.24)&(points[:,:,1]<.73))
    if radial_workspace:
        radius=np.linalg.norm(points[:,:,:2],axis=-1)
        allowed=np.isfinite(depth)&(points[:,:,2]>.21)&(points[:,:,2]<.39)&(radius>.30)&(radius<.74)
    # Keep locally horizontal top surfaces; same-color stack side faces must
    # not connect two different height levels into one region.
    gradient_v,gradient_u=np.gradient(depth)
    allowed &= (np.abs(gradient_v)<.0015)&(np.abs(gradient_u)<.0015)
    labels[~allowed]=-1
    seen=np.zeros(labels.shape,dtype=bool); detections=[]
    height,width=labels.shape
    for y,x in zip(*np.where(labels>=0)):
        if seen[y,x]:continue
        color=int(labels[y,x]); todo=[(y,x)];seen[y,x]=True; pixels=[]
        while todo:
            v,u=todo.pop();pixels.append((v,u))
            for vv,uu in ((v-1,u),(v+1,u),(v,u-1),(v,u+1)):
                if 0<=vv<height and 0<=uu<width and not seen[vv,uu] and labels[vv,uu]==color and abs(depth[vv,uu]-depth[v,u])<.008:
                    seen[vv,uu]=True;todo.append((vv,uu))
        if len(pixels)<20:continue
        coords=np.array(pixels); cloud=points[coords[:,0],coords[:,1]]
        extent=np.ptp(cloud[:,:2],axis=0)
        if np.any(extent<.020) or np.any(extent>max_extent) or np.ptp(cloud[:,2])>.006:continue
        center=(cloud.min(axis=0)+cloud.max(axis=0))/2
        center[2]-=.02
        detections.append(Detection(color,tuple(center),len(pixels)))
    return detections
