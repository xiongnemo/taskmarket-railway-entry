"""Offline intersecting-corridor railway design, deterministic."""
import os,sys,json
for _var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[_var]="2"
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
EPS=1e-8
def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]

class Design:
    def __init__(self,city):
        self.X=np.asarray(city['people'],float)
        self.peaks=np.asarray(city['peaks'],float)
        self.n=len(self.peaks)
        xy=self.X[:,:2]; W=self.X[:,2].astype(np.float32)
        self.W=W; self.total=float(W.sum())
        n=self.n
        rem=cdist(xy,self.peaks).min(1)
        local=(cdist(xy,xy)<=1.45).astype(np.float32)
        pts=list(self.peaks)
        for _ in range(150):
            w=local @ (W*(rem>1.05))
            w[rem<1.4]=0
            j=int(w.argmax())
            if w[j]<=0:break
            pts.append(xy[j].copy())
            rem=np.minimum(rem,np.linalg.norm(xy-xy[j],axis=1))
        del local
        self.P=np.asarray(pts); self.D=cdist(self.P,self.P);m=len(self.P)
        A,B=np.triu_indices(m,1)
        D=self.D[A,B]
        keep=(D>EPS)&((D<=27.)|((A<n)&(B<n)))
        self.A=A[keep];self.B=B[keep];self.L=D[keep]
        self.a=self.P[self.A];self.b=self.P[self.B];self.v=self.b-self.a
        self.ids={(int(a),int(b)):i for i,(a,b) in enumerate(zip(self.A,self.B))}
        # Add geometric corridors independent of station location; centre or offset
        # short sections around demand peaks and additional demand centres.
        start=[];end=[]
        seeds=self.P[:min(len(self.P),150)]
        for angle in np.arange(0,np.pi,np.pi/6):
            along=np.array([np.cos(angle),np.sin(angle)])
            side=np.array([-along[1],along[0]])
            for offset in (-.45,0.,.45):
                C=seeds+offset*side
                for length in (2.8,5.5,9.5,16.):
                    u=C-length/2*along;v=C+length/2*along
                    good=(np.abs(u)<=30.48).all(1)&(np.abs(v)<=30.48).all(1)
                    start.append(u[good]);end.append(v[good])
        self.a=np.vstack([self.a,*start]);self.b=np.vstack([self.b,*end]);self.v=self.b-self.a
        self.L=np.linalg.norm(self.v,axis=1)
        # Coverage is conservatively computed against continuous lines.
        cover=np.empty((len(self.a),len(xy)),dtype=bool)
        for lo in range(0,len(self.a),128):
            v=self.v[lo:lo+128]; a=self.a[lo:lo+128]
            r=xy[None,:,:]-a[:,None,:]
            t=np.clip((r*v[:,None,:]).sum(2)/(v*v).sum(1)[:,None],0,1)
            cover[lo:lo+len(a)]=np.square(r-t[:,:,None]*v[:,None,:]).sum(2)<=.998**2
        self.cover=cover
        self.weights=cover.astype(np.float32)
        self.intersection_cache={}
    def edge(self,a,b):
        return self.ids[(min(a,b),max(a,b))]
    def intersects(self,k):
        # Candidate segments with shared endpoints, crossings, or collinear overlap.
        if k in self.intersection_cache:return self.intersection_cache[k]
        q=self.a[k]-self.a
        v=self.v
        w=self.v[k]
        den=cross(v,w)
        out=np.zeros(len(v),bool); good=np.abs(den)>EPS
        t=cross(q[good],w)/den[good];u=cross(q[good],v[good])/den[good]
        out[good]=(t>=-EPS)&(t<=1+EPS)&(u>=-EPS)&(u<=1+EPS)
        co=(~good)&(np.abs(cross(q,v))<EPS)
        if co.any():
            vv=v[co]; qq=q[co]; d=(vv*vv).sum(1)
            r=(qq*vv).sum(1)/d;s=((qq+w)*vv).sum(1)/d
            out[co]=(np.minimum(r,s)<=1+EPS)&(np.maximum(r,s)>=-EPS)
        self.intersection_cache[k]=out
        return out
    def planar(self,selected):
        # Each genuine crossing of physical tracks is a junction. Split overlapping
        # collinear tracks as well, so common track is counted only once.
        ss=np.asarray(sorted(selected),int); a=self.a[ss];v=self.v[ss]; b=self.b[ss]
        nodes=self.peaks.tolist()
        ids={tuple(np.round(p,8)):i for i,p in enumerate(nodes)}
        def node(p):
            k=tuple(np.round(p,8))
            if k not in ids:
                ids[k]=len(nodes);nodes.append([float(p[0]),float(p[1])])
            return ids[k]
        splits=[[(0.,node(p)),(1.,node(q))] for p,q in zip(a,b)]
        i,j=np.triu_indices(len(ss),1)
        den=cross(v[i],v[j]); q=a[j]-a[i]
        ok=np.abs(den)>EPS
        ii,jj=i[ok],j[ok];dd=den[ok];qq=q[ok]
        t=cross(qq,v[jj])/dd;u=cross(qq,v[ii])/dd
        hit=(t>=-EPS)&(t<=1+EPS)&(u>=-EPS)&(u<=1+EPS)
        for I,J,T,U in zip(ii[hit],jj[hit],t[hit],u[hit]):
            T=float(np.clip(T,0,1));U=float(np.clip(U,0,1)); k=node(a[I]+T*v[I])
            splits[I].append((T,k));splits[J].append((U,k))
        col=(~ok)&(np.abs(cross(q,v[i]))<EPS)
        for I,J in zip(i[col],j[col]):
            for src,dst in ((I,J),(J,I)):
                den2=float(v[dst]@v[dst])
                for p in (a[src],b[src]):
                    t=float((p-a[dst])@v[dst]/den2)
                    if -EPS <= t <= 1+EPS:
                        splits[dst].append((min(1,max(0,t)),node(p)))
        edges=set()
        for split in splits:
            s=sorted(split)
            for (_,x),(_,y) in zip(s,s[1:]):
                if x!=y and np.linalg.norm(np.asarray(nodes[x])-nodes[y])>EPS:
                    edges.add(tuple(sorted((x,y))))
        return np.asarray(nodes),sorted(edges)
    def topology(self,selected,stretch,quantile,return_net=False):
        P,E=self.planar(selected);n=self.n
        g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(E)
        # All prescribed peaks and all constructed track belong to one component.
        reach=nx.node_connected_component(g,0)
        if len(reach)!=len(g):return False
        g.remove_edges_from(list(nx.bridges(g)))
        if not set(range(n)).issubset(nx.node_connected_component(g,0)):return False
        if not E:return False
        xy=np.asarray(E); i,j=xy.T; L=np.linalg.norm(P[i]-P[j],axis=1)
        M=csr_matrix((np.r_[L,L],(np.r_[i,j],np.r_[j,i])),shape=(len(P),len(P)))
        d=shortest_path(M,directed=False,indices=np.arange(n))[:,:n]
        u,v=np.triu_indices(n,1)
        ratios=d[u,v]/self.D[u,v]
        if ratios.mean()>stretch or np.quantile(ratios,.9)>quantile:return False
        if return_net:return P,E
        return True
    def backbone(self,stretch):
        n=self.n;D=self.D
        chosen=set(self.edge(a,b) for a,b in zip(*minimum_spanning_tree(D[:n,:n]).nonzero()))
        # Add cycle edges using the bridge tree. This first step uses peak-only graph.
        while True:
            g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from((int(self.A[k]),int(self.B[k])) for k in chosen)
            bridges=list(nx.bridges(g))
            if not bridges:break
            g.remove_edges_from(bridges)
            parts={u:i for i,c in enumerate(nx.connected_components(g)) for u in c}
            T=nx.Graph()
            for a,b in bridges:T.add_edge(parts[a],parts[b],weight=D[a,b])
            lengths=dict(nx.all_pairs_dijkstra_path_length(T,weight='weight'))
            candidates=[(lengths.get(parts[a],{}).get(parts[b],0)/max(D[a,b],EPS),a,b) for a in range(n) for b in range(a+1,n) if self.edge(a,b) not in chosen]
            if not candidates:break
            _,a,b=max(candidates);chosen.add(self.edge(a,b))
        # Direct peak shortcuts chosen with true junctions accounted for.
        pairs=np.triu_indices(n,1)
        for _ in range(n*2):
            P,E=self.planar(chosen);i,j=np.asarray(E).T
            L=np.linalg.norm(P[i]-P[j],axis=1)
            M=csr_matrix((np.r_[L,L],(np.r_[i,j],np.r_[j,i])),shape=(len(P),len(P)))
            dist=shortest_path(M,directed=False,indices=np.arange(n))[:,:n]
            ratio=dist[pairs]/D[pairs]
            if ratio.mean()<=stretch and np.quantile(ratio,.9)<=1.62:break
            best=(-1,None)
            for a,b in zip(*pairs):
                k=self.edge(a,b)
                if k in chosen:continue
                via=np.minimum(dist[:,a,None]+D[a,b]+dist[b,None,:],dist[:,b,None]+D[a,b]+dist[a,None,:])
                gain=np.maximum(dist-via,0)[pairs]/D[pairs]
                val=(gain*(1+np.maximum(ratio-1.45,0))).sum()/D[a,b]
                if val>best[0]:best=(val,k)
            if best[1] is None or best[0]<=0:break
            chosen.add(best[1])
        return chosen
    def grow(self,target=.76,stretch=1.32,power=1.):
        selected=self.backbone(stretch)
        cover=self.cover; W=self.W;L=self.L
        counts=cover[list(selected)].sum(0)
        eligible=np.zeros(len(L),bool)
        for k in sorted(selected):eligible|=self.intersects(k)
        while W[counts>0].sum()/self.total<target:
            gain=self.weights @ (W*(counts==0))
            vals=np.where(eligible,gain/np.power(L,power),-1.)
            vals[list(selected)]=-1
            k=int(vals.argmax())
            if vals[k]<=0:break
            selected.add(k);counts+=cover[k];eligible|=self.intersects(k)
        # Constrained pruning: recompute geometry and routes, not only abstract endpoints.
        for k in sorted(selected,key=lambda k:(-L[k],k)):
            trial=selected-{k}
            if float(W[(counts-cover[k])>0].sum())/self.total <target-.001:continue
            if self.topology(trial,stretch+.015,1.65):
                selected=trial;counts-=cover[k]
        P,E=self.planar(selected)
        return self.refine(P,E,target-.002,stretch+.017)
    def refine(self,P,E,target,stretch):
        n=self.n; W=self.W; X=self.X[:,:2]; pair=np.triu_indices(n,1)
        P=P.copy(); E=set(tuple(e) for e in E)
        def segment(a,b):
            r=X-a;v=b-a; d=float(v@v)
            if d<EPS:return np.square(r).sum(1)<=.998**2
            t=np.clip(r@v/d,0,1)
            return np.square(r-t[:,None]*v).sum(1)<=.998**2
        def key(a,b):return tuple(sorted((int(a),int(b))))
        covers={e:segment(P[e[0]],P[e[1]]) for e in E}
        counts=sum(covers.values(),np.zeros(len(W),dtype=np.int32))
        mincov=target*self.total
        def ok(C):return float(W[C>0].sum())>=mincov
        def valid(E):
            g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(E)
            if len(nx.node_connected_component(g,0))!=len(g):return False
            g.remove_edges_from(list(nx.bridges(g)))
            if not set(range(n)).issubset(nx.node_connected_component(g,0)):return False
            i,j=np.asarray(sorted(E)).T
            L=np.linalg.norm(P[i]-P[j],axis=1)
            M=csr_matrix((np.r_[L,L],(np.r_[i,j],np.r_[j,i])),shape=(len(P),len(P)))
            d=shortest_path(M,directed=False,indices=np.arange(n))[:,:n]
            ratio=d[pair]/self.D[pair]
            return ratio.mean()<=stretch and np.quantile(ratio,.9)<=1.66
        def prune():
            nonlocal counts,E
            # Reconsider individual track between junctions; discard a disconnected
            # branch only when no peak is lost and enough local demand remains.
            for e in sorted(E,key=lambda e:(-np.linalg.norm(P[e[0]]-P[e[1]]),e)):
                if e not in E:continue
                trial=E-{e}
                g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from(trial)
                reach=nx.node_connected_component(g,0)
                if not set(range(n)).issubset(reach):continue
                removed=E-{k for k in trial if k[0] in reach and k[1] in reach}
                C=counts-sum((covers[x] for x in removed),np.zeros(len(W),np.int32))
                if not ok(C):continue
                T=E-removed
                if valid(T):
                    E=T;counts=C
                    for x in removed:del covers[x]
        def straighten():
            nonlocal E,counts
            g=nx.Graph();g.add_edges_from(E)
            for x in sorted(g):
                if x<n or x not in g or g.degree(x)!=2:continue
                a,b=sorted(g[x]); old=[key(a,x),key(b,x)]; new=key(a,b)
                if any(e not in E for e in old) or new in E:continue
                if np.linalg.norm(P[a]-P[b])+1e-5>=sum(np.linalg.norm(P[i]-P[j]) for i,j in old):continue
                c=segment(P[a],P[b])
                C=counts-covers[old[0]]-covers[old[1]]+c
                if not ok(C):continue
                T=(E-set(old))|{new}
                # Distances only shorten; full check guards connectivity/bridge logic.
                if not valid(T):continue
                E=T;counts=C;covers[new]=c
                for e in old:del covers[e]
                g.remove_node(x);g.add_edge(a,b)
        def trim():
            nonlocal counts
            g=nx.Graph();g.add_edges_from(E)
            for x in sorted(g):
                if x<n or g.degree(x)!=1:continue
                a=next(iter(g[x]));e=key(a,x)
                base=counts-covers[e]
                p=P[a].copy();v=P[x]-p
                # Lowest fraction of leaf required by coverage. Keep a tiny segment
                # where zero-length would produce a degenerate track.
                lo,hi=.005,1.
                if not ok(base+segment(p,p+hi*v)):continue
                for _ in range(14):
                    mid=(lo+hi)/2
                    if ok(base+segment(p,p+mid*v)):hi=mid
                    else:lo=mid
                P[x]=p+hi*v;c=segment(p,P[x]);counts=base+c;covers[e]=c
        prune();straighten();trim();prune();straighten();trim()
        members=sorted(set(range(n))|{i for e in E for i in e})
        ren={i:j for j,i in enumerate(members)}
        return {'nodes':P[members].tolist(),'links':[[ren[a],ren[b]] for a,b in sorted(E)],'peaks':list(range(n))}
def main():
    with open(sys.argv[1]) as f:city=json.load(f)
    D=Design(city)
    # Larger cities and concentrated demand can support more extensive service.
    # Floor the target conservatively; do not use city identity or reference network.
    top=float(np.sort(D.W)[-500:].sum())/D.total
    target=float(np.clip(.713+.06*np.log(D.total/4e6)+.10*(top-.5),.713,.78))
    candidates=[]
    for power,stretch in [(1.,1.32),(.84,1.30),(1.15,1.31)]:
        net=D.grow(target=target,stretch=stretch,power=power)
        P=np.asarray(net['nodes']); E=np.asarray(net['links'])
        length=float(np.linalg.norm(P[E[:,0]]-P[E[:,1]],axis=1).sum())
        candidates.append((length,net))
    out=min(candidates,key=lambda p:p[0])[1]
    with open(sys.argv[2],'w') as f:json.dump(out,f)
if __name__=='__main__':main()
