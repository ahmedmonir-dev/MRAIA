import sys; sys.path.insert(0,'.')
import numpy as np,cv2,torch
from tools.benchmark_video import load_frames
from VITON.frame_processor import FrameProcessor
from composition.scene_fit import LongTopHider
fr,fps=load_frames('test_data/example_input.mp4',300)
p=FrameProcessor(['hoodie_B_vmsdp2ta']); p.switch_to_target_garment(0); p.debug=True
H=LongTopHider(); rows=[]; stat={}
for i,f in enumerate(fr):
    p(f.copy(),t=i/fps)
    if i%10: continue
    if p.last_debug is None: continue
    r=p.last_debug['raw']; lab=r['iuv'][...,0]; legs=np.isin(lab,[7,8,9,10,11,12,13,14])
    cov=(r['alpha']>.5)&(r['occlusion']<128)
    if not cov.any(): continue
    ys=np.nonzero(cov.any(1))[0]; h=ys[-1]-ys[0]; yy=np.arange(f.shape[0])[:,None]
    cases={'plain frame (no long top)':f}
    shirt=np.median(f[cov&np.isin(lab,[1,2])],0)
    tex=(f.astype(float).mean(2,keepdims=True)-f[legs].mean())*.3
    def paint(m,c): 
        g=f.copy().astype(float); g[m]=(c+tex)[m]; return g.clip(0,255).astype(np.uint8)
    m=legs&(yy<ys[-1]+.35*h); 
    cases['long shirt']=paint(m,shirt); cases['coat to the ankle']=paint(legs,shirt)
    grey=f.copy().astype(float); pt=(lab>0)&np.isin(lab,[1,2]); grey[pt]=np.median(f[legs],0); cases['top same colour as trousers']=grey.astype(np.uint8)
    dim=f.copy().astype(float); dm=legs&(yy<ys[-1]+.35*h); dim[dm]=(shirt*(.65+.35*((np.arange(f.shape[1])//6%2)[None,:,None]*1.0))+tex)[dm] if False else (np.broadcast_to(shirt*(.7+.3*(np.arange(f.shape[1])//6%2))[None,:,None],f.shape)+tex)[dm]; cases['long shirt with strong folds']=dim.clip(0,255).astype(np.uint8)
    checker=f.copy(); t=np.isin(lab,[1,2])|m; ck=((np.indices(lab.shape).sum(0)//8)%2).astype(bool); checker[t&ck]=(30,30,180); checker[t&~ck]=(230,230,230); cases['patterned long shirt']=checker
    for n,x in cases.items():
        a=torch.from_numpy(x).cuda(); L=torch.from_numpy(lab).cuda(); C=torch.from_numpy(cov).cuda()
        y=H(a,L,C).cpu().numpy(); ch=(np.abs(y.astype(int)-x).max(2)>3)&~cov
        below=m&~cov; s=stat.setdefault(n,[])
        s.append((ch.sum(),np.abs(x.astype(int)-f)[below].mean(),np.abs(y.astype(int)-f)[below].mean(),ch[~(m|(lab==0))].sum()))
        if n=='long shirt' and i in (30,180,240):
            z=[q.copy() for q in (f,x,y)]
            for q in z: q[cov]=r['garment'][cov]
            rows.append(np.hstack([q[380:960,150:470] for q in z]))
    del cases
for n,s in stat.items(): print(n,'frames',len(s),'changed px %.0f, error vs truth in band: before %.1f after %.1f, changed outside band %.0f'%tuple(np.mean(s,0)))
cv2.imwrite(sys.argv[1]+'/long.jpg',np.hstack(rows))
