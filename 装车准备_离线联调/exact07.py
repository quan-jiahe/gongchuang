"""Passive, 480² benchmark variants. Input & output contract fixed to the verified B3 export."""
import cv2,numpy as np
from variants import Lookup,SplitLookup
from rescue_perception import Detection

class OriginalPost:
    """Keep all Ultralytics NMS and coordinate operations identical to ArmDetector."""
    def post(self,raw):
        import torch
        from ultralytics.utils import nms,ops
        with torch.inference_mode():
            # NMS modifies its input. Never write to a shared ARM inference buffer.
            boxes=nms.non_max_suppression(torch.from_numpy(raw[:,:10].copy()),
                    conf_thres=.2,iou_thres=.45,classes=list(self.classes))[0]
            boxes[:,:4]=ops.scale_boxes((480,480),boxes[:,:4],(480,640))
        return [Detection(self.classes[int(k)],score,x1,y1,x2,y2)
                for x1,y1,x2,y2,score,k in boxes.tolist()]

class Guard(OriginalPost):
    """Use original tie-breaking; only take the standalone path with distinct confidences."""
    guarded=0
    tie_frames=0
    def post(self,raw):
        if raw.shape[0]!=1 or raw.shape[1]<10 or raw.shape[2]!=4725 or raw.dtype!=np.float32:
            raise ValueError('unexpected ARM output')
        a=raw[0,:10]
        ids=np.flatnonzero(np.max(a[6:10],axis=0)>np.float32(.20))
        if not len(ids):return []
        rows=a[:,ids].T
        if not np.isfinite(rows).all():raise ValueError('invalid model data')
        cls=rows[:,4:].argmax(axis=1)
        ok=cls>=2
        rows=rows[ok];cls=cls[ok]
        if not len(rows):return []
        scores=rows[np.arange(len(rows)),4+cls]
        if len(set(scores.tolist()))!=len(scores):
            self.guarded+=1;self.tie_frames+=1
            return super().post(raw)
        if len(rows)>256 or (rows[:,2:4]<=0).any():
            self.guarded+=1
            return super().post(raw)
        # Use float32 for both half-extents and inverse letterbox, as in the torch reference.
        xy=rows[:,:2];half=rows[:,2:4]*np.float32(.5)
        boxes=np.column_stack((xy-half,xy+half))
        # Matching reference class offsets also preserves its float32 IoU rounding.
        shifted=boxes+cls[:,None].astype(np.float32)*np.float32(7680)
        shifted[:,2:]-=shifted[:,:2]
        keep=np.asarray(cv2.dnn.NMSBoxes(shifted.tolist(),scores.tolist(),.2,.45),dtype=int).ravel()[:300]
        boxes=boxes[keep]
        boxes[:,1::2]-=np.float32(60)
        boxes/=np.float32(.75)
        np.clip(boxes[:,0::2],0.,640.,out=boxes[:,0::2])
        np.clip(boxes[:,1::2],0.,480.,out=boxes[:,1::2])
        return [Detection(self.classes[int(cls[k])],float(scores[k]),*box) for k,box in zip(keep,boxes.tolist())]

class OriginalLookup(OriginalPost,Lookup):pass
class GuardedLookup(Guard,Lookup):pass
class GuardedSplit(Guard,SplitLookup):pass
