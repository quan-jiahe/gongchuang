"""H2=0 pixel contours measured on the unpainted 640x480 camera frames.

B3-gate-20261231-205819-764674, 001_DOWN_EMPTY and 002_OBSERVE.
Coordinates are (column, row) from top left. Do not scale to the VNC window.
"""
import cv2
import numpy as np

PROFILE='H2-0-205819'
SOURCE='B3-gate-20261231-205819-764674'
EMPTY_SHA='3289a175acb85f89dbae6c100530d50057c55a86a11df2136dfdc75403e78cde'
SINGLE_SHA='bcc445d653e31e5a4200af30002bac7dcfa972fbba68b41d35a66cc35cb0983c'
# The two visible edges of the bar have different slopes and apex positions.
OUTER=[(0,319),(130,286),(284,246),(290,246),(480,287),(600,312),(620,318),(639,329)]
INNER=[(121,338),(287,287),(482,338)]
LEFT=[(121,338),(122,343),(105,375),(93,400),(74,440),(58,479)]
RIGHT=[(482,338),(495,365),(490,373),(506,409),(514,438),(531,479)]
# The tips are partly hidden when the V is down. Upper contours are clipped by the frame.
L_TIP=[(0,411),(21,385),(21,354),(25,345),(38,332),(105,313),(122,343)]
R_TIP=[(639,333),(609,324),(572,325),(512,312),(490,312),(481,334),(486,347)]
UP_OUT_L=[(0,86),(70,45),(130,12),(158,0)]
UP_OUT_R=[(275,0),(307,7),(404,45),(530,94),(600,124),(639,142)]
UP_IN=[(0,131),(75,92),(180,40),(215,25),(221,25),(318,63),(405,97),(600,167),(639,184)]
CYAN=(255,244,35)
GOLD=(10,202,255)


def outline(view,pose):
    """Draw the hardware itself. A dashed line is only the projected closing edge."""
    if pose not in ('open','down'):
        return
    def trace(points,color=CYAN):
        cv2.polylines(view,[np.int32(points)],False,color,1,cv2.LINE_AA)
    if pose=='down':
        trace(OUTER)
        trace(INNER)
        trace(LEFT)
        trace(RIGHT)
    else:
        trace(L_TIP+LEFT[2:])
        trace(R_TIP+RIGHT[1:])
        if pose=='open':
            for edge in (UP_OUT_L,UP_OUT_R,UP_IN):
                trace(edge)
        for a,b in zip(INNER,INNER[1:]):
            pts=np.rint(np.linspace(a,b,33)).astype(np.int32)
            for i in range(0,32,2):
                trace(pts[i:i+2],GOLD)
