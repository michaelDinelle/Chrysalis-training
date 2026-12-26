"""Compare the first held-out spans from three real validation pools on the same checkpoint."""
import sys,json,subprocess
from pathlib import Path
if len(sys.argv)==2:
    results=[]
    for backend in ('cpu','cuda'):
        raw=subprocess.check_output([sys.executable,__file__,sys.argv[1],backend],text=True)
        results.append(json.loads(raw.strip().splitlines()[-1]))
    delta=max(abs(a-b) for a,b in zip(*results))
    print(json.dumps(dict(cpu=results[0],cuda=results[1],max_loss_delta=delta)))
    assert delta<0.1
else:
    import torch,numpy as np
    if sys.argv[2]=='cpu':sys.modules['kernels.depth_attn']=None
    import score
    score.DEVICE=torch.device(sys.argv[2])
    m,_=score.load(sys.argv[1])
    p=score.Pack(False)
    for name in ('code_py','dclm','math'):
        row=np.fromfile('data/train/'+name+'/val.bin',np.uint16,count=512).tolist()
        if 0 in row[1:]:row=row[:row.index(0,1)]
        if 2 in row:row=row[:row.index(2)]
        assert len(row)>2
        at=p.doc(row,0,-1)
        p.rows.extend(range(at,at+len(row)-1))
        p.targets.extend(row[1:])
        p.sizes.append(len(row)-1)
    print(json.dumps(score.forward_packed(m,p)[0]))
