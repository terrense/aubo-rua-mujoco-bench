"""Independent vectorized audit of the contact ID projection.

Recorded contact manifolds are from GPU PhysX. This check reclassifies their
body-level points, not just the IDs emitted by the recording script.
"""
import numpy as np

def require(ok,msg):
    if not ok:raise ValueError(msg)

def classify(rows, column, path, geom, q):
    out=rows[:,column]
    if path.startswith('/Workshop/part'):
        return np.all(out==int(path.split('/Workshop/part')[1]))
    if path.startswith('/Line/push'):
        return np.all(out==geom.index('cap'+path[-1]))
    if path=='/Item':
        return np.all(out==geom.index('slice0'))
    if path.startswith('/World/'):
        _,_,arm,link=path.split('/')
        if link.startswith('jaw'):
            expected=geom.index(arm+'_'+link+'_pad')
            # Item and push-button points have exactly one jaw pose, XYZW.
            xyz=rows[:,5:8].astype('f')
            center=rows[:,13:16].astype('f')
            vec=rows[:,16:19].astype('f')
            scalar=rows[:,19:20].astype('f')
            require(np.max(np.abs(np.linalg.norm(rows[:,16:20],axis=1)-1))<2.e-5,'jaw orientation')
            dr=xyz-center
            cross=np.cross(vec,dr)
            local=dr+2*np.cross(vec,cross-scalar*dr)
            pad=((np.abs(local[:,0])<=.0135)&(np.abs(local[:,1])<=.006)&
                 (local[:,2]>=.155)&(local[:,2]<=.180))
            return np.array_equal(out,expected-1+pad.astype(int))
        names=['base_link','shoulder_Link','upperArm_Link','foreArm_Link','wrist1_Link','wrist2_Link','wrist3_Link']
        return np.all(out==geom.index(arm+'_link'+str(names.index(link))))
    if path not in ('/Line/agv','/Line/carrier'):
        raise ValueError('Unknown body '+path)
    x,y,z=rows[:,5:8].T
    tick=rows[:,0].astype(int)-1
    if path=='/Line/agv':
        dx=x+3.88-q[tick,16]
        dy=y+1.65-q[tick,17]
        a=q[tick,18]
        u,v=dx*np.cos(a)+dy*np.sin(a),dy*np.cos(a)-dx*np.sin(a)
        h,width,depth,name,rim=.433,.211,.165,'cart','cart_wall_'
    else:
        u,v=x+.242-q[tick,19],y
        h,width,depth,name,rim=.665,.181,.110,'tray','rim_'
    flat=((np.abs(z-h)<.002)&(np.abs(rows[:,10])>.94)&
          (np.abs(u)<=width+.001)&(np.abs(v)<=depth+.001))
    edge_x=np.abs(u)-width>np.abs(v)-depth
    xwall=np.where(u>0,geom.index(rim+'x1'),geom.index(rim+'x-1'))
    ywall=np.where(v>0,geom.index(rim+'y1'),geom.index(rim+'y-1'))
    expected=np.where(flat,geom.index(name),np.where(edge_x,xwall,ywall))
    return np.array_equal(out,expected)

def audit_points(c,ids,geometry,q):
    require(len(c)>0,'missing point evidence')
    require(np.array_equal(c[:,:5],np.rint(c[:,:5])),'noninteger indices')
    geom=ids['geom']
    require([r['name'] for r in geometry['model']['geom']]==geom,'inconsistent geometry IDs')
    require(np.max(abs(np.linalg.norm(c[:,8:11],axis=1)-1.))<1.e-4,'contact normal')
    require(np.min(c[:,0])>=1 and np.max(c[:,0])<=len(q),'contact tick')
    require(np.min(c[:,3:5])>=0 and np.max(c[:,3:5])<len(geom),'geometry index')
    n=len(ids['filters'][0])
    require(len(set(ids['sensors']))==len(ids['sensors'])==len(ids['filters']),'sensor count')
    require(all(len(set(row))==len(row)==n for row in ids['filters']),'filter count')
    require(c[:,1].min()>=0 and c[:,1].max()<len(ids['sensors']) and
            c[:,2].min()>=0 and c[:,2].max()<n,'sensor index')
    ab=c[:,1].astype(int)*n+c[:,2].astype(int)
    for key in np.unique(ab):
        i,j=divmod(key,n)
        a=ids['sensors'][i]
        b=ids['filters'][i][j]
        require(a!=b,'self contact')
        points=c[ab==key]
        require('/jaw' not in a or '/jaw' not in b,'ambiguous dual jaw contact pose')
        require(classify(points,3,a,geom,q) and classify(points,4,b,geom,q),'contact projection '+a+' '+b)
    # Keep distinct positive-force or penetrating contacts. Speculative
    # contacts with a positive gap and no normal impulse cannot score.
    touching=c[(c[:,12]!=0)|(c[:,11]<=0)]
    if not len(touching):return {}
    triples=touching[:,[0,3,4]].astype(np.int64)
    triples=triples[np.r_[True,np.any(np.diff(triples,axis=0),axis=1)]]
    result={}
    for k,a,b in triples.tolist():result.setdefault(k,set()).add((a,b))
    return result

