"""10 Hz pyramidal flow and causal monocular sphere tracking for engineering runs.

Only camera frames, camera calibration and robot odometry enter this module.
The sphere-size prior is a task prior, never a per-world true radius.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from research.flynav_v03.features import assets
from research.flynav_v01.projection import ColumnProjector


class MotionVision:
    def __init__(self):
        self.data, _, _ = assets()
        self.projector = ColumnProjector(self.data, (128,128), 8)
        self.reset()

    def reset(self):
        self.previous = None
        self.tracks = []
        self.previous_pose = None

    @staticmethod
    def detect(image, mask):
        # The benchmark has textured dark spheres against a brighter surround.
        # This detector is an explicit benchmark visual prior, not general vision.
        fg = ((image < .445) & mask).astype(np.uint8)
        fg = cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_ = cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        detections=[]
        for contour in contours:
            x,y,w,h=cv2.boundingRect(contour)
            if cv2.contourArea(contour)<8 or not y<64<y+h or h<4:continue
            # Estimate angular radius from vertical silhouette, preserving edge objects.
            radius=max(64-y,y+h-64)-.5
            if radius<=1:continue
            cx=x+(w-1)/2
            clipped=x<=1 or x+w>=127
            if clipped:
                cx=(x+w-1-radius*np.sqrt(1+((x+w-1-63.5)/64)**2)) if x<=1 else (x+radius*np.sqrt(1+((x-63.5)/64)**2))
            bearing=np.arctan((cx-63.5)/64)
            # Fixed .22 m prior with conservative clearance padding downstream.
            distance=.22*np.sqrt(1+(64/radius)**2)
            detections.append((distance,bearing,float(np.clip(radius/8,0,1))))
        return sorted(detections)[:8]

    def step(self,image,mask,pose,motion,dt=.1):
        image=np.asarray(image,np.float32);mask=np.asarray(mask,bool)
        gray=(image*255).astype(np.uint8)
        if self.previous is None:
            flow=np.zeros((128,128,2),np.float32);valid=np.zeros((128,128),bool)
        else:
            flow=cv2.calcOpticalFlowFarneback(self.previous,gray,None,.5,4,19,4,7,1.5,0)
            backward=cv2.calcOpticalFlowFarneback(gray,self.previous,None,.5,4,19,4,7,1.5,0)
            yy,xx=np.mgrid[:128,:128].astype(np.float32)
            # Backward sampling at forward destinations tests correspondence consistency.
            bx=cv2.remap(backward,xx+flow[...,0],yy+flow[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            warp=cv2.remap(gray.astype(np.float32),xx+flow[...,0],yy+flow[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            valid=mask & (xx+flow[...,0]>2)&(xx+flow[...,0]<125)&(yy+flow[...,1]>2)&(yy+flow[...,1]<125)
            valid &= np.linalg.norm(flow+bx,axis=-1)<1.8
            valid &= np.abs(warp-self.previous)<35
        self.previous=gray
        velocity=flow/dt
        yy,xx=np.mgrid[:128,:128]
        # Rotational component is inferable from measured robot yaw, not object truth.
        rotation=np.stack([(64+(xx-63.5)**2/64)*motion[1],(xx-63.5)*(yy-63.5)/64*motion[1]],-1)
        residual=velocity-rotation
        grid=[]
        for y in range(4):
            for x in range(8):
                sl=np.s_[y*32:(y+1)*32,x*16:(x+1)*16];v=valid[sl]
                f=residual[sl][v]
                grid.extend([*(np.clip(f.mean(0)/80,-2,2) if len(f) else [0,0]),v.mean()])
        signed=.5*(np.gradient(velocity[...,0],axis=1)+np.gradient(velocity[...,1],axis=0))
        expansion=np.where(valid,np.maximum(signed,0),0)
        cells=[]
        for side in ['L','R']:
            p=self.projector.project(expansion,valid,side)
            cells.extend(self.data[side].kernel@np.nan_to_num(p['values']))
        position=np.asarray(pose[:2]);heading=pose[2]
        forward=np.array([np.cos(heading),np.sin(heading)]);right=np.array([np.sin(heading),-np.cos(heading)])
        detections=[]
        for distance,bearing,confidence in self.detect(image,mask):
            detections.append((position+distance*(np.cos(bearing)*forward+np.sin(bearing)*right),confidence))
        for tr in self.tracks:
            tr['position']=tr['position']+tr['velocity']*dt;tr['age']+=dt
        matched=set();used=set()
        if self.tracks and detections:
            costs=np.array([[np.linalg.norm(tr['position']-p) for p,c in detections] for tr in self.tracks])
            ii,jj=linear_sum_assignment(costs)
            for i,j in zip(ii,jj):
                if costs[i,j]>.8:continue
                tr=self.tracks[i];p,confidence=detections[j]
                innovation=p-tr['position']
                tr['velocity']=np.clip(tr['velocity']+.12*innovation/dt,-1.1,1.1)
                tr['position']+=.65*innovation;tr['age']=0;tr['confidence']=confidence
                matched.add(i);used.add(j)
        for j,(p,c) in enumerate(detections):
            if j not in used:self.tracks.append(dict(position=p,velocity=np.zeros(2),age=0.,confidence=c))
        self.tracks=[tr for tr in self.tracks if tr['age']<3.5 and np.linalg.norm(tr['position']-position)<8]
        self.tracks=sorted(self.tracks,key=lambda tr:np.linalg.norm(tr['position']-position))[:8]
        objects=np.zeros((8,8),np.float32)
        for i,tr in enumerate(self.tracks):
            d=tr['position']-position;v=tr['velocity']-motion[0]*forward
            objects[i]=[d@forward/5,d@right/3,v@forward,v@right,1/(np.linalg.norm(d)+.2),tr['confidence'],tr['age']/3.5,1]
        appearance=cv2.resize(image,(16,8),interpolation=cv2.INTER_AREA).ravel()
        return dict(visual=np.r_[appearance,grid,objects.ravel()].astype(np.float32),cells=np.log1p(np.maximum(cells,0)).astype(np.float32),objects=objects,flow_coverage=float(valid.mean()))
