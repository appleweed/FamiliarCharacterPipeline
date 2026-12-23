"""Which GNM Body vertex each GNM Head vertex is: python gnm_head_map.py <out.npy>

The two models share the head layout but not its vertex order. Eyes, teeth and tongue keep their order within each part; the
skin does not, so it is matched by walking both meshes quad by quad from one quad found by position."""
import numpy as np, collections, sys
OUT = sys.argv[1]
from scipy.spatial import cKDTree
from gnm.shape import gnm_numpy
V4=gnm_numpy.GNMMajorVersion.V4
g=gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.BODY)
h=gnm_numpy.GNM.from_remote(version=V4, variant=gnm_numpy.GNMVariant.HEAD)
Hq=np.array(h.quads); Bq=np.array(g.quads); H=np.array(h.template_vertex_positions); Ball=np.array(g.template_vertex_positions)
hi=np.array(g.vertex_group_indices('head')); inh=np.zeros(g.num_vertices,bool); inh[hi]=True; B=Ball[hi]
def umeyama(A,Bq_):
    ca,cb=A.mean(0),Bq_.mean(0); U,S,Vt=np.linalg.svd((Bq_-cb).T@(A-ca)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D@Vt; s=(S*np.diag(D)).sum()/((A-ca)**2).sum(); return s,R,cb-s*R@ca
s=np.ptp(B[:,1])/np.ptp(H[:,1]); R=np.eye(3); t=B.mean(0)-s*H.mean(0); kd=cKDTree(B)
for i in range(30):
    dd,n_=kd.query(s*H@R.T+t); s,R,t=umeyama(H,B[n_])
dd,n_=kd.query(s*H@R.T+t); nn=hi[n_]
def edges(Q):
    e={}
    for qi,q in enumerate(Q.tolist()):
        for k in range(4): e[(q[k],q[(k+1)%4])]=(qi,k)
    return e
He,Be=edges(Hq),edges(Bq)
bq_lookup={}
for qi,q in enumerate(Bq.tolist()):
    for r in range(4): bq_lookup[tuple(q[r:]+q[:r])]=(qi,r)
m2=-np.ones(h.num_vertices,int)
for name in h.mesh_component_names:
    a=np.sort(np.array(h.vertex_group_indices(name))); b=np.sort(np.array(g.vertex_group_indices(name))); m2[a]=b[inh[b]]
skin=np.zeros(h.num_vertices,bool); skin[np.array(h.vertex_group_indices('skin'))]=True
cand=[q for q in range(len(Hq)) if skin[Hq[q][0]] and tuple(int(x) for x in nn[Hq[q]]) in bq_lookup and dd[Hq[q]].max()<0.0005]
print('candidate seeds', len(cand))
for sd in cand[:20]:
    mm=-np.ones(h.num_vertices,int); done=np.zeros(len(Hq),bool); bad=0
    dq=collections.deque([(sd,tuple(int(x) for x in nn[Hq[sd]]))])
    while dq:
        qh,bv=dq.popleft()
        if done[qh]: continue
        hv=Hq[qh].tolist()
        if any(mm[v]>=0 and mm[v]!=b for v,b in zip(hv,bv)): bad+=1; continue
        done[qh]=True
        for v,b in zip(hv,bv): mm[v]=b
        for k in range(4):
            o=He.get((hv[(k+1)%4],hv[k])); ob=Be.get((bv[(k+1)%4],bv[k]))
            if o is None or ob is None or done[o[0]]: continue
            qb2=Bq[ob[0]].tolist(); dq.append((o[0], tuple(qb2[(ob[1]-o[1]+j)%4] for j in range(4))))
    print('seed', sd, 'bad', bad, 'mapped skin', (mm[skin]>=0).sum(), skin.sum())
    if not bad and (mm[skin]>=0).all(): m2[skin]=mm[skin]; break
print('quads exact', sum(tuple(q) in bq_lookup for q in m2[Hq].tolist()), len(Hq), 'unique', len(np.unique(m2)), 'in head group', inh[m2].all())
P=s*H@R.T+t; d=np.linalg.norm(P-Ball[m2],axis=1); print('template distance mm median', np.median(d)*1000, 'max', d.max()*1000)
np.save(OUT, m2)
