"""30 grain descriptors: 12 geometry, 12 color, 6 masked GLCM.
All geometric quantities are in original image pixels, not physical units.
"""
import cv2
import numpy as np

NAMES = ('area','perimeter','major_axis','minor_axis','aspect_ratio','circularity',
         'eccentricity','solidity','extent','convexity','feret_max','feret_min',
         'mean_r','mean_g','mean_b','std_r','std_g','std_b',
         'mean_l','mean_a','mean_lab_b','std_l','std_a','std_lab_b',
         'glcm_contrast','glcm_dissimilarity','glcm_homogeneity','glcm_asm',
         'glcm_correlation','glcm_entropy')
VERSION = 'morph30-border-lab-v1'


def foreground(rgb):
    """Border-color background model, Otsu on Lab distance; no labels/masks used."""
    h,w = rgb.shape[:2]
    if min(h,w)<5: raise ValueError('image too small')
    lab = cv2.cvtColor(rgb.astype(np.float32)/255., cv2.COLOR_RGB2LAB)
    border = np.concatenate([lab[0],lab[-1],lab[1:-1,0],lab[1:-1,-1]])
    bg = np.median(border,axis=0)
    dist = np.linalg.norm(lab-bg,axis=2)
    scale = max(float(dist.max()),1e-6)
    d8 = np.round(dist/scale*255).astype(np.uint8)
    _, mask = cv2.threshold(d8,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    # Reject tiny isolated noise only; keep multiple grain/impurity components.
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask,connectivity=8)
    minimum = max(2, int(h*w*0.0001))
    keep = np.flatnonzero(stats[:,cv2.CC_STAT_AREA]>=minimum)
    keep = keep[keep!=0]
    mask = np.isin(ids,keep)
    fraction = mask.mean()
    if mask.sum()<5 or fraction<0.002 or fraction>0.98:
        raise ValueError(f'implausible foreground fraction {fraction:.5f}')
    return mask


def geometry(mask):
    ys,xs = np.nonzero(mask)
    pts = np.column_stack([xs,ys]).astype(np.float32)
    area = float(len(pts))
    contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    perimeter = float(sum(cv2.arcLength(c,True) for c in contours))
    hull = cv2.convexHull(pts).reshape(-1,2).astype(np.float64)
    hull_area = float(cv2.contourArea(hull.astype(np.float32)))
    hull_perim = float(cv2.arcLength(hull.astype(np.float32),True))
    # Moment-equivalent ellipse; +1/12 accounts for the finite area of a pixel.
    eig = np.linalg.eigvalsh(np.cov(pts.T,bias=True)+np.eye(2)/12.)
    minor,major = 4*np.sqrt(np.maximum(eig,1e-9))
    rw,rh = cv2.minAreaRect(pts)[1]
    if len(hull)<3 or perimeter<=0 or hull_area<=0: raise ValueError('degenerate contour')
    edges = np.roll(hull,-1,axis=0)-hull
    lengths = np.linalg.norm(edges,axis=1)
    normals = np.column_stack([-edges[:,1],edges[:,0]])/np.maximum(lengths[:,None],1e-12)
    projected = hull @ normals.T
    feret_min = np.ptp(projected,axis=0).min()
    feret_max = max(np.sqrt(((hull-p)**2).sum(axis=1)).max() for p in hull)
    return [area,perimeter,major,minor,major/minor,4*np.pi*area/perimeter**2,
            np.sqrt(max(0,1-(minor/major)**2)),min(1.,area/(hull_area+0.5*hull_perim+1)),
            min(1.,area/((rw+1)*(rh+1))),min(1.,hull_perim/perimeter),feret_max,feret_min]


def texture(rgb,mask):
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)//8
    i,j = np.indices((32,32)); diff = i-j
    out=[]
    for dy,dx in [(0,1),(1,1),(1,0),(1,-1)]:
        h,w=mask.shape
        a=(slice(0,h-dy),slice(max(0,-dx),min(w,w-dx)))
        b=(slice(dy,h),slice(max(0,dx),min(w,w+dx)))
        valid=mask[a]&mask[b]
        if not valid.any(): continue
        counts=np.bincount(32*gray[a][valid].astype(np.int64)+gray[b][valid],minlength=1024).reshape(32,32)
        p=counts+counts.T; p=p/p.sum()
        mi=(p*i).sum(); mj=(p*j).sum()
        denom=np.sqrt((p*(i-mi)**2).sum()*(p*(j-mj)**2).sum())
        corr=(p*(i-mi)*(j-mj)).sum()/denom if denom>1e-12 else 1.
        nz=p[p>0]
        out.append([(p*diff**2).sum(),(p*abs(diff)).sum(),(p/(1+diff**2)).sum(),
                    (p*p).sum(),corr,-(nz*np.log(nz)).sum()])
    if not out: raise ValueError('no foreground GLCM pairs')
    return np.mean(out,axis=0)


def extract(rgb):
    mask=foreground(rgb)
    lab=cv2.cvtColor(rgb.astype(np.float32)/255.,cv2.COLOR_RGB2LAB)
    r=rgb[mask].astype(np.float64)/255.; l=lab[mask].astype(np.float64)
    v=np.array([*geometry(mask),*r.mean(0),*r.std(0),*l.mean(0),*l.std(0),*texture(rgb,mask)],np.float32)
    if v.shape!=(30,) or not np.isfinite(v).all(): raise ValueError('nonfinite descriptor')
    return v,mask
