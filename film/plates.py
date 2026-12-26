"""Turns finished world frames into scene-linear plates for the insides of the drops."""
import numpy as np, sys, os, math, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import OpenEXR
def wexr(p, x): OpenEXR.File({'compression': OpenEXR.DWAA_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGB': np.ascontiguousarray(x.astype(np.float16))}).write(p)
def rexr(p): return OpenEXR.File(p).channels()['RGB'].pixels.astype(np.float32)
def atlas(srcs, out, bokeh):
    """srcs: 6 linear plates -> graded tiles + two tiles of upside-down forest"""
    g = [(1, 1, 1), (1.1, 1.1, 1.1), (1.1, 1.05, 1.0), (.50, .72, 1.15), (1.1, .80, .66), (1.15, .92, .74)]; T = []
    for s, c in zip(srcs, g): T.append(cv2.resize(s, (960, 540), interpolation=cv2.INTER_AREA) * np.array(c, np.float32))
    h, w = bokeh.shape[:2]
    for cx, k in ((.565, 1.0), (.50, .9)):
        q = bokeh[int(.12 * h):int(.88 * h), int((cx - .19) * w):int((cx + .19) * w)][::-1, ::-1]; T.append(cv2.resize(cv2.GaussianBlur(q.astype(np.float32), (0, 0), 3), (960, 540)) * np.array([.95, 1.12, .95], np.float32) * 1.15 * k)
    wexr(out, np.concatenate(T, 1))
