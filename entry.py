"""Offline intersecting-corridor railway design, deterministic."""
import os,sys,json
for _var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[_var]="2"
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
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
        # Neighbourhoods and segment coverage are sparse in a 60 km box.
        # Avoid gigabytes of useless dense floating-point zeros.
        neigh=cKDTree(xy).query_ball_point(xy,1.45,return_sorted=True)
        sizes=np.fromiter((len(a) for a in neigh),dtype=np.int32,count=len(xy))
        indptr=np.r_[0,np.cumsum(sizes,dtype=np.int64)]
        indices=np.concatenate(neigh).astype(np.int32)
        local=csr_matrix((np.ones(len(indices),np.float32),indices,indptr),shape=(len(xy),len(xy)))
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
        seeds=self.P[:min(len(self.P),200)]
        for angle in np.arange(0,np.pi,np.pi/12):
            along=np.array([np.cos(angle),np.sin(angle)])
            side=np.array([-along[1],along[0]])
            for offset in (-.50,0.,.50):
                C=seeds+offset*side
                for length in (1.4,2.4,4.5,8.,13.,20.):
                    u=C-length/2*along;v=C+length/2*along
                    good=(np.abs(u)<=30.48).all(1)&(np.abs(v)<=30.48).all(1)
                    start.append(u[good]);end.append(v[good])
        # Bound coverage-matrix storage using the size of this anonymous map;
        # keep all base candidate links and a deterministic diverse corridor sample.
        more_a=np.vstack(start); more_b=np.vstack(end)
        budget=max(0,min(len(more_a),int(400_000_000/max(1,len(xy)))-len(self.a)))
        if budget<len(more_a):
            take=np.floor(np.linspace(0,len(more_a),budget,endpoint=False)).astype(int)
            more_a=more_a[take];more_b=more_b[take]
        self.a=np.vstack((self.a,more_a));self.b=np.vstack((self.b,more_b));self.v=self.b-self.a
        self.L=np.linalg.norm(self.v,axis=1)
        # Coverage is conservatively computed against continuous lines.
        cover=np.empty((len(self.a),len(xy)),dtype=bool)
        for lo in range(0,len(self.a),128):
            v=self.v[lo:lo+128]; a=self.a[lo:lo+128]
            r=xy[None,:,:]-a[:,None,:]
            t=np.clip((r*v[:,None,:]).sum(2)/(v*v).sum(1)[:,None],0,1)
            cover[lo:lo+len(a)]=np.square(r-t[:,:,None]*v[:,None,:]).sum(2)<=.998**2
        self.cover=cover
        self.weights=csr_matrix(cover,dtype=np.float32)
        self.intersection_cache={}
        # Intervals along the same physical straight track can be shared.
        # Evaluate *incremental* track when a candidate extends an existing line.
        unit=self.v/self.L[:,None]
        flip=(unit[:,0]<-EPS)|((np.abs(unit[:,0])<=EPS)&(unit[:,1]<0))
        unit[flip]*=-1.
        angle=np.arctan2(unit[:,1],unit[:,0])
        offset=cross(unit,self.a)
        keys=list(zip(np.round(angle,8),np.round(offset,7)))
        groups={}
        for k,key in enumerate(keys):groups.setdefault(key,[]).append(k)
        self.line_keys=keys
        self.line_groups={key:np.asarray(ids,int) for key,ids in groups.items()}
        p=(self.a*unit).sum(1);q=(self.b*unit).sum(1)
        self.line_lo=np.minimum(p,q);self.line_hi=np.maximum(p,q)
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
    def exact_augment(self,chosen,mode):
        """Minimum-weight tree augmentation: every tree edge belongs to a real cycle."""
        from ortools.sat.python import cp_model
        n=self.n;D=self.D;tree=nx.Graph();tree.add_nodes_from(range(n))
        tree_edges=[(int(self.A[k]),int(self.B[k])) for k in sorted(chosen)]
        for a,b in tree_edges:tree.add_edge(a,b,w=float(D[a,b]))
        edge_ids={tuple(sorted(e)):i for i,e in enumerate(tree_edges)}
        A=self.P[[a for a,b in tree_edges]];B=self.P[[b for a,b in tree_edges]]
        cover=[];pairs=[];cost=[]
        for a in range(n):
            for b in range(a+1,n):
                k=self.edge(a,b)
                if k in chosen:continue
                q=self.P[a];v=self.P[b]-q;w=B-A;z=A-q
                col=(np.abs(cross(v,w))<1e-7)&(np.abs(cross(v,z))<1e-7)
                if col.any():
                    tt=(z[col]@v)/(v@v);uu=((z[col]+w[col])@v)/(v@v)
                    if np.any(np.minimum(1,np.maximum(tt,uu))-np.maximum(0,np.minimum(tt,uu))>1e-6):continue
                path=nx.shortest_path(tree,a,b)
                edges=[edge_ids[tuple(sorted(e))] for e in zip(path[:-1],path[1:])]
                dist=sum(D[u,v] for u,v in zip(path[:-1],path[1:]))
                length=D[a,b]
                penalty=0.16 if mode==2 else 0.
                discounted=length/(1+penalty*max(0.,dist/length-1.))
                pairs.append(k);cover.append(edges);cost.append(max(1,int(np.ceil(discounted*1000))))
        model=cp_model.CpModel();vs=[model.NewBoolVar(f'x{i}') for i in range(len(pairs))]
        for e in range(len(tree_edges)):
            candidates=[vs[i] for i,edges in enumerate(cover) if e in edges]
            if not candidates:return chosen
            model.Add(sum(candidates)>=1)
        model.Minimize(sum(c*x for c,x in zip(cost,vs)))
        solver=cp_model.CpSolver();solver.parameters.num_search_workers=1
        solver.parameters.random_seed=41;solver.parameters.max_deterministic_time=.65
        result=solver.Solve(model)
        if result in (cp_model.OPTIMAL,cp_model.FEASIBLE):
            return chosen|{k for k,x in zip(pairs,vs) if solver.Value(x)}
        return chosen
    def backbone(self,stretch,augment=0):
        n=self.n;D=self.D
        chosen=set(self.edge(a,b) for a,b in zip(*minimum_spanning_tree(D[:n,:n]).nonzero()))
        if augment:
            try:chosen=self.exact_augment(chosen,augment)
            except (ImportError,ValueError,RuntimeError):pass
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
    def bend_backbone(self,selected,stretch):
        """Route some essential backbone track through demand before adding spurs."""
        cover=self.cover;W=self.W;L=self.L;counts=cover[list(selected)].sum(0)
        for k in sorted(selected,key=lambda k:(-L[k],k)):
            if k not in selected or k>=len(self.A) or L[k]<2.:continue
            a,b=int(self.A[k]),int(self.B[k]);base=counts-cover[k]
            rem=base==0; lost=float(W[cover[k]&rem].sum())
            gain=self.weights @ (W*(counts==0))
            # Require bend to compete with the best currently reachable coverage link.
            eligible=np.zeros(len(L),bool)
            for e in sorted(selected):eligible|=self.intersects(e)
            g=eligible&(gain>0)
            efficient=float(np.max(gain[g]/L[g])) if g.any() else 0.
            options=[]
            for c in range(len(self.P)):
                if c in (a,b):continue
                km1=self.ids.get((min(a,c),max(a,c)));km2=self.ids.get((min(b,c),max(b,c)))
                if km1 is None or km2 is None:continue
                new={km1,km2}-selected
                extra=sum(L[e] for e in new)-L[k]
                if extra>min(5.,.24*L[k]):continue
                if not new:delta=-lost
                else:delta=float(W[np.any(cover[list(new)],axis=0)&rem].sum())-lost
                if extra>=0 and delta<=max(0.,.45*efficient*extra):continue
                if extra<0 and delta<-.05*efficient*(-extra):continue
                value=delta-max(0.,extra)*max(1.,.60*efficient)
                # Take the net gain in coverage valued at a local opportunity cost.
                options.append((-value,float(extra),c,km1,km2))
            for _,extra,c,e1,e2 in sorted(options)[:5]:
                trial=(selected-{k})|{e1,e2}
                if not self.topology(trial,stretch+.012,1.65):continue
                add={e1,e2}-selected
                selected=trial;counts=base
                for e in add:counts+=cover[e]
                break
        return selected
    def grow(self,target=.76,stretch=1.32,power=1.,bend=False,augment=0):
        selected=self.backbone(stretch,augment)
        if bend:selected=self.bend_backbone(selected,stretch)
        cover=self.cover; W=self.W;L=self.L
        counts=cover[list(selected)].sum(0)
        eligible=np.zeros(len(L),bool)
        for k in sorted(selected):eligible|=self.intersects(k)
        effective=L.copy();intervals={}
        def update_length(k):
            key=self.line_keys[k];old=intervals.get(key,[])
            merged=[]
            for a,b in sorted(old+[(float(self.line_lo[k]),float(self.line_hi[k]))]):
                if merged and a<=merged[-1][1]+1e-8:
                    merged[-1]=(merged[-1][0],max(merged[-1][1],b))
                else:merged.append((a,b))
            intervals[key]=merged
            ids=self.line_groups[key];left=self.line_lo[ids];right=self.line_hi[ids]
            overlap=np.zeros(len(ids))
            for a,b in merged:
                overlap+=np.maximum(0.,np.minimum(right,b)-np.maximum(left,a))
            effective[ids]=np.maximum(0.,L[ids]-overlap)
        for k in sorted(selected):update_length(k)
        while W[counts>0].sum()/self.total<target:
            gain=self.weights @ (W*(counts==0))
            denominator=np.power(np.maximum(.06,effective),power)
            vals=np.where(eligible & (effective>1e-5),gain/denominator,-1.)
            vals[list(selected)]=-1
            k=int(vals.argmax())
            if vals[k]<=0:break
            selected.add(k);counts+=cover[k];eligible|=self.intersects(k);update_length(k)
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
        def relocate():
            nonlocal counts
            g=nx.Graph();g.add_edges_from(E)
            # Move non-peak junctions toward a geometric median of neighbouring
            # stations, accepting only actual track savings with coverage and routing.
            order=sorted((x for x in g if x>=n and g.degree(x)>=2),
                         key=lambda x:(-sum(np.linalg.norm(P[x]-P[a]) for a in g[x]),x))
            for x in order:
                neighbours=sorted(g[x]);old=P[x].copy(); Q=P[neighbours]
                old_length=np.linalg.norm(Q-old,axis=1).sum()
                med=old.copy()
                for _ in range(16):
                    d=np.maximum(np.linalg.norm(Q-med,axis=1),1e-5)
                    med=(Q/d[:,None]).sum(0)/(1/d).sum()
                if np.linalg.norm(Q-med,axis=1).sum()>=old_length-.02:continue
                edges=[key(x,a) for a in neighbours]
                base=counts-sum((covers[k] for k in edges),np.zeros(len(W),np.int32))
                for a in (1.,.70,.40,.20):
                    q=old+a*(med-old)
                    if np.min(np.linalg.norm(Q-q,axis=1))<.03:continue
                    if np.linalg.norm(Q-q,axis=1).sum()>=old_length-.01:continue
                    new=[segment(q,P[i]) for i in neighbours]
                    C=base+sum(new,np.zeros(len(W),np.int32))
                    if not ok(C):continue
                    P[x]=q
                    if valid(E):
                        counts=C
                        for e,c in zip(edges,new):covers[e]=c
                        break
                    P[x]=old
        def steinerize():
            nonlocal P,E,counts
            g=nx.Graph();g.add_edges_from(E)
            ideas=[]
            # Combine two nearby branches into a shared trunk with a genuine
            # Steiner junction when the total physical track is shorter.
            for x in sorted(g):
                nb=sorted(g[x])
                if len(nb)<3:continue
                for ii,a in enumerate(nb):
                    for b in nb[ii+1:]:
                        Q=P[[x,a,b]];old=P[x].copy();med=Q.mean(0)
                        for _ in range(20):
                            d=np.maximum(np.linalg.norm(Q-med,axis=1),1e-5)
                            med=(Q/d[:,None]).sum(0)/(1/d).sum()
                        old_length=np.linalg.norm(P[x]-P[a])+np.linalg.norm(P[x]-P[b])
                        savings=old_length-np.linalg.norm(Q-med,axis=1).sum()
                        if savings>.15 and np.min(np.linalg.norm(Q-med,axis=1))>.04:
                            ideas.append((-float(savings),x,a,b,med))
            ideas.sort(key=lambda t:t[:4])
            for _,x,a,b,med in ideas[:140]:
                ea,eb=key(x,a),key(x,b)
                if ea not in E or eb not in E:continue
                # Current positions (existing vertex coordinates don't change during this pass).
                base=counts-covers[ea]-covers[eb]
                old_length=np.linalg.norm(P[x]-P[a])+np.linalg.norm(P[x]-P[b])
                for f in (1.,.7,.4):
                    q=P[x]+f*(med-P[x])
                    Q=P[[x,a,b]]
                    if np.min(np.linalg.norm(Q-q,axis=1))<.04:continue
                    if np.linalg.norm(Q-q,axis=1).sum()>=old_length-.06:continue
                    cs=[segment(q,p) for p in Q]
                    C=base+sum(cs,np.zeros(len(W),np.int32))
                    if not ok(C):continue
                    new=len(P);es=[key(new,i) for i in (x,a,b)]
                    T=E-{ea,eb}|set(es)
                    oldP=P;P=np.vstack((P,q))
                    if valid(T):
                        E=T;counts=C
                        del covers[ea];del covers[eb]
                        for e,c in zip(es,cs):covers[e]=c
                        break
                    P=oldP
        prune();straighten();trim();relocate();steinerize();prune();straighten();trim();relocate();steinerize();prune();trim()
        members=sorted(set(range(n))|{i for e in E for i in e})
        ren={i:j for j,i in enumerate(members)}
        return {'nodes':P[members].tolist(),'links':[[ren[a],ren[b]] for a,b in sorted(E)],'peaks':list(range(n))}
def ensure_resilience(net):
    """Certify physical graph resilience and add genuinely distinct track as needed."""
    P=np.asarray(net['nodes'],float)
    E=set(tuple(sorted(e)) for e in net['links'])
    peaks=set(net['peaks']); root=min(peaks);n=len(peaks)
    def add(a,b):
        if a!=b:E.add(tuple(sorted((int(a),int(b)))))
    def connected_graph():
        G=nx.Graph();G.add_nodes_from(peaks);G.add_edges_from(E)
        return G
    # Defensive repair in case numeric geometric merging broke a connection.
    for _ in range(n):
        G=connected_graph();main=nx.node_connected_component(G,root)
        if len(main)==len(G):break
        rest=sorted(set(G)-main);main=sorted(main)
        D=cdist(P[main],P[rest]);i,j=np.unravel_index(int(D.argmin()),D.shape)
        if D[i,j]<EPS:break
        add(main[i],rest[j])
    def usable(a,b):
        if a==b or tuple(sorted((a,b))) in E:return False
        v=P[b]-P[a];L=float(v@v)
        if L<.03**2:return False
        cur=np.array(sorted(E)); A=P[cur[:,0]]; B=P[cur[:,1]]
        # Adding another edge along the same physical track is not redundancy.
        w=B-A;q=A-P[a]
        col=(np.abs(cross(v,w))<1e-6)&(np.abs(cross(v,q))<1e-6)
        if col.any():
            t=(q[col]@v)/L;u=((q[col]+w[col])@v)/L
            overlap=np.minimum(1,np.maximum(t,u))-np.maximum(0,np.minimum(t,u))
            if np.any(overlap>1e-6):return False
        return True
    for _ in range(n+1):
        G=connected_graph(); bridges=list(nx.bridges(G));G.remove_edges_from(bridges)
        parts=[sorted(c) for c in nx.connected_components(G)]
        ids={u:i for i,c in enumerate(parts) for u in c}
        terminals=sorted({ids[p] for p in peaks})
        if len(terminals)==1:break
        T=nx.Graph();T.add_nodes_from(range(len(parts)))
        for a,b in bridges:T.add_edge(ids[a],ids[b],w=float(np.linalg.norm(P[a]-P[b])))
        counts={i:0 for i in T}
        for p in peaks:counts[ids[p]]+=1
        rootpart=ids[root];par={b:a for a,b in nx.dfs_edges(T,rootpart)}
        for u in nx.dfs_postorder_nodes(T,rootpart):
            if u in par:
                a=par[u];counts[a]+=counts[u]
                if not 0<counts[u]<n:T[a][u]['w']=0.
        distances=dict(nx.all_pairs_dijkstra_path_length(T,weight='w'))
        best=None
        for i,aa in enumerate(terminals):
            A=parts[aa]
            for bb in terminals[i+1:]:
                B=parts[bb]
                w=distances.get(aa,{}).get(bb,0.)
                if w<=0:continue
                ds=cdist(P[A],P[B])
                order=np.argsort(ds,axis=None,kind='stable')
                for idx in order[:min(50,len(order))]:
                    x,y=np.unravel_index(idx,ds.shape);a,b=A[x],B[y]
                    if not usable(a,b):continue
                    score=w/ds[x,y]
                    cand=(float(score),-float(ds[x,y]),-a,-b)
                    if best is None or cand>best[0]:best=(cand,a,b)
                    break
        if best is not None:
            add(best[1],best[2]);continue
        # Rare collinear or two-station case: take a spatially distinct bend rather
        # than duplicating an existing edge. The route is charged its actual length.
        pair=None
        for p in sorted(peaks):
            for q in sorted(peaks):
                if ids[p]==ids[q]:continue
                dist=float(np.linalg.norm(P[p]-P[q]))
                if dist>EPS and (pair is None or (dist,p,q)<pair):pair=(dist,p,q)
        if pair is None:break
        dist,a,b=pair;v=(P[b]-P[a])/dist;perp=np.array([-v[1],v[0]])
        center=(P[a]+P[b])/2
        points=[center+sign*offset*perp for offset in (.5,1.,1.5) for sign in (1,-1)]
        q=next((q for q in points if np.max(np.abs(q))<=30.49),None)
        if q is None:break
        k=len(P);P=np.vstack([P,q]);add(a,k);add(k,b)
    return {'nodes':P.tolist(),'links':[list(e) for e in sorted(E)],'peaks':net['peaks']}

def measure(net,city):
    from scipy.spatial import cKDTree
    P=np.asarray(net['nodes']); E=np.asarray(net['links']);pk=np.array(net['peaks'])
    X=np.asarray(city['people']);xy=X[:,:2];W=X[:,2]
    G=nx.Graph();G.add_nodes_from(pk);G.add_edges_from(map(tuple,E))
    reach=nx.node_connected_component(G,int(pk[0]))
    connected=set(pk).issubset(reach) and len(reach)==len(G)
    G.remove_edges_from(list(nx.bridges(G)))
    safe=connected and set(pk).issubset(nx.node_connected_component(G,int(pk[0])))
    track=P[E[:,1]]-P[E[:,0]];L=np.linalg.norm(track,axis=1)
    # Same sample spacing and strict four-decimal metrics as the official checker.
    samples=np.vstack([a+v*np.linspace(0,1,max(2,int(l/.05)+1))[:,None] for a,v,l in zip(P[E[:,0]],track,L)])
    near=cKDTree(samples).query(xy)[0]<=1.
    cov=round(float(W[near].sum()/W.sum()),4)
    i,j=E.T;M=csr_matrix((np.r_[L,L],(np.r_[i,j],np.r_[j,i])),shape=(len(P),len(P)))
    d=shortest_path(M,directed=False,indices=pk)[:,pk]
    a,b=np.triu_indices(len(pk),1);direct=cdist(P[pk],P[pk])
    det=round(float(np.mean(d[a,b]/direct[a,b])),4)
    return float(L.sum()),cov,det,safe

def swap_segments(D,net,city,target):
    """Replace expensive leaf track by shorter connected high-coverage corridors."""
    W=D.W; X=D.X[:,:2]; target_weight=(target-.0012)*D.total
    def segment(p,q):
        v=q-p;r=X-p; dd=float(v@v)
        if dd<EPS:return np.square(r).sum(1)<=.998**2
        t=np.clip(r@v/dd,0,1)
        return np.square(r-t[:,None]*v).sum(1)<=.998**2
    def graph(P,E):
        G=nx.Graph();G.add_nodes_from(range(D.n));G.add_edges_from(map(tuple,E));return G
    def intersects(p,q,A,B):
        v=q-p;w=B-A;r=A-p;den=cross(v,w)
        good=np.abs(den)>EPS
        t=cross(r[good],w[good])/den[good];u=cross(r[good],v)/den[good]
        if np.any((t>=-EPS)&(t<=1+EPS)&(u>=-EPS)&(u<=1+EPS)):return True
        col=(~good)&(np.abs(cross(r,v))<EPS)
        if not np.any(col):return False
        t=(r[col]@v)/(v@v);u=((r[col]+w[col])@v)/(v@v)
        return bool(np.any((np.minimum(t,u)<=1+EPS)&(np.maximum(t,u)>=-EPS)))
    def planar_segments(A,B):
        old=(D.a,D.b,D.v)
        D.a,D.b,D.v=A,B,B-A
        try:P,E=D.planar(range(len(A)))
        finally:D.a,D.b,D.v=old
        return {'nodes':P.tolist(),'links':[list(e) for e in E],'peaks':list(range(D.n))}
    length,cov,det,safe=measure(net,city)
    if not safe:return net
    # Try expensive leaves, then destroy two nearby spurs as a bundle and
    # replace them with a single better corridor where possible.
    for phase in (1,2,1):
        P=np.asarray(net['nodes']); E=np.asarray(net['links']);G=graph(P,E)
        leaves=sorted((i for i in G if i>=D.n and G.degree(i)==1),
                      key=lambda x:(-np.linalg.norm(P[x]-P[next(iter(G[x]))]),x))
        if phase==1:
            groups=[(x,) for x in leaves[:12]]
        else:
            L={x:np.linalg.norm(P[x]-P[next(iter(G[x]))]) for x in leaves}
            pairs=[(a,b) for i,a in enumerate(leaves[:28]) for b in leaves[i+1:28] if np.linalg.norm(P[a]-P[b])<12.]
            groups=sorted(pairs,key=lambda ab:(-(L[ab[0]]+L[ab[1]])/(1+.12*np.linalg.norm(P[ab[0]]-P[ab[1]])),ab))[:18]
        # Remember endpoint coordinates, because planarization renumbers nodes.
        old_groups=[[P[i].copy() for i in group] for group in groups]
        for group in old_groups:
            P=np.asarray(net['nodes']);E=np.asarray(net['links']);G=graph(P,E)
            cuts=[];removed_length=0.
            for q in group:
                d=np.linalg.norm(P-q,axis=1);x=int(d.argmin())
                if d[x]>1e-6 or x<D.n or x not in G or G.degree(x)!=1:break
                a=next(iter(G[x]));cuts.append(tuple(sorted((a,x))))
                removed_length+=float(np.linalg.norm(P[a]-P[x]))
            if len(cuts)!=len(group) or len(set(cuts))<len(group):continue
            keep=np.array([tuple(e) not in cuts for e in E])
            if keep.all():continue
            T=E[keep]; A=P[T[:,0]]; B=P[T[:,1]]
            if removed_length<.3:continue
            covmask=np.zeros(len(W),bool)
            for r,s in zip(A,B):covmask|=segment(r,s)
            missing=target_weight-float(W[covmask].sum())
            if missing<=0:poss=[None]
            else:
                gain=D.weights @ (W*~covmask)
                ids=np.flatnonzero((D.L<removed_length-.08)&(gain>=missing))
                order=sorted(ids.tolist(),key=lambda k:(D.L[k],-float(gain[k]),k))
                poss=order[:80]
            for k in poss:
                if k is None:newA,newB=A,B
                else:
                    p,q=D.a[k],D.b[k]
                    if not intersects(p,q,A,B):continue
                    newA=np.vstack((A,p));newB=np.vstack((B,q))
                try:cand=planar_segments(newA,newB);L,C,d,s=measure(cand,city)
                except (ValueError,KeyError,nx.NetworkXException):continue
                if s and C>=target-.002 and d<=1.335 and L<length-.07:
                    net=cand;length,cov,det,safe=L,C,d,s;break
    return net

def main():
    with open(sys.argv[1]) as f:city=json.load(f)
    D=Design(city)
    target=.776
    candidates=[]
    for power,stretch,bend,aug in [(1.,1.30,False,0),(.94,1.315,False,0),(.84,1.29,True,0),
                                     (1.,1.315,True,0),(.84,1.30,False,1),
                                     (1.,1.31,True,1),(1.12,1.30,False,2),
                                     (.94,1.315,True,2)]:
        net=ensure_resilience(D.grow(target=target,stretch=stretch,power=power,bend=bend,augment=aug))
        length,cov,det,safe=measure(net,city)
        # Enforce a positive numeric reserve from the chosen internal thresholds;
        # rank feasible candidates by real track length, never by the known city.
        deficit=(max(0.,.773-cov)*700+max(0.,det-1.335)*500+(0. if safe else 1e5))
        candidates.append((length+deficit,length,net))
    out=min(candidates,key=lambda x:(x[0],x[1]))[2]
    out=swap_segments(D,out,city,target)
    with open(sys.argv[2],'w') as f:json.dump(out,f)
if __name__=='__main__':main()
