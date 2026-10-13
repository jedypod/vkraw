"""Freeze the accepted C++ scalar CPU reference, before optimizing Rust."""
from pathlib import Path
import importlib.util,numpy as np,json,sys
P=Path(sys.argv[1]) # Nuke highlight experiment root with compiled CPU reference library.
s=importlib.util.spec_from_file_location('accepted_shared_green',P/'experiments/bayer-shared-green/validate.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
out=Path(__file__).with_name('minrest.txt');out.parent.mkdir(exist_ok=True)
records=[];rng=np.random.default_rng(4407)
with out.open('w') as f:
 f.write('# Accepted BayerSharedGreen_v1 CPU: cap 8, tolerance .0001, threshold .96, no median.\n')
 for pattern in range(4):
  for name,h,w in [('ramp',33,49),('texture',35,47),('tiny',3,5),('small',2,2)]:
   ch=a.channels(w,h,pattern);yy,xx=np.mgrid[:h,:w];light=.2+2.5*xx/max(1,w-1);truth=light*np.array([.8,.55,.23])[ch];obs=np.minimum(truth,1).astype(np.float32)
   if name=='texture':obs=np.where((xx>9)&(xx<37)&(yy>7)&(yy<27),1,rng.uniform(.1,.92,(h,w))).astype(np.float32);obs[5,7]=-.01
   raw=np.zeros((h,w,4),np.float32)
   for k in range(3):raw[...,k]=np.where(ch==k,obs,0)
   raw[...,3]=1;expected,stats=a.solve(raw,pattern=pattern,iterations=8,tolerance=.0001,median=0)
   f.write(f'case {name}_{pattern} {w} {h} {pattern}\n')
   for x,y in zip(obs.ravel(),expected[...,:3].sum(-1).ravel()):f.write(f'{float(x):.9g} {float(y):.9g}\n')
   records.append(dict(name=f'{name}_{pattern}',stats=stats.tolist()))
print(json.dumps(records,indent=2))
