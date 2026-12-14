"""Spatially varying covariance for projected noisy residuals."""
if __package__:
    from .weak_fit import LOG20,B,MASS,RHO,estimate,whiten,matrices,solvent,basis,np
else:
    from weak_fit import LOG20,B,MASS,RHO,estimate,whiten,matrices,solvent,basis,np
from scipy.linalg import cholesky_banded, solve_banded, cho_solve_banded

def derivatives(c,coeff):
    u=c/2
    return 1.5*((1-u)**2*(coeff[1]-coeff[0])+2*u*(1-u)*(coeff[2]-coeff[1])+u*u*(coeff[3]-coeff[2]))


def jacobian(y,io,theta,modes):
    # Frozen-state Jacobian of projected diffusion, migration and storage.
    # Temporal nonlinear cross-terms in the solvent path are approximated by linearization at each time.
    nt,nx=y.shape
    c=y.astype(float)
    c+=1.-c.mean(axis=1,keepdims=True)
    c[0]=1.
    f=.5*(c[:,1:]+c[:,:-1])
    k=np.pi*np.arange(1,modes+1)
    psi=np.sin(k[:,None]*np.arange(1,nx)/nx)
    rho2=1.5*1500*((1-f/2)*(RHO[2]-2*RHO[1]+RHO[0])+(f/2)*(RHO[3]-2*RHO[2]+RHO[1]))
    s=solvent(f)
    sp=1500*derivatives(f,RHO)-MASS
    al=1-f*sp/s
    ap=-(sp*al+f*rho2)/s
    D=.1*np.exp(LOG20*(basis(f)@theta[:4]))
    A=al*D
    dA=D*(ap+LOG20*al*derivatives(f,theta[:4]))
    g=.5*(dA*np.diff(c,axis=1)-1.25*io/nx*derivatives(f,theta[4:]))
    P=np.zeros((nt,modes,nx))
    P[:,:,:-1]=psi*(g-A)[:,None,:]
    P[:,:,1:]+=psi*(g+A)[:,None,:]
    S=np.zeros_like(P)
    S[:,:,:-1]=np.cumsum((psi*(f/s)[:,None,:])[:,:,::-1],axis=2)[:,:,::-1]*(1500*derivatives(c[:,:-1],RHO)-MASS)[:,None,:]-np.cumsum(psi[:,::-1],axis=1)[:,::-1]
    S/=nx**2
    J=np.concatenate([P,S],axis=1)
    J-=J.mean(axis=2,keepdims=True)
    J[0]=0.
    return J


def local(y,times,io,raw,theta,nq,drop=0,observed=None):
    Y,k,W=raw
    nm=len(k)
    nt,nx=y.shape
    drop=min(drop,nt-2)
    J=jacobian(y,io,theta,nm)
    G=J@J.transpose(0,2,1)
    W=W[drop:]
    delta=np.diff(np.eye(nt),axis=0)[drop:]
    x=np.stack([W,delta],axis=-1)
    n=len(W)
    band=min(n,2*nq-1)
    # Temporal covariance is block-banded; each output depends on a short
    # stencil of neighboring times. Assemble lower triangle in LAPACK format.
    ab=np.zeros((nm*band,n*nm))

    g=G.reshape(nt,2,nm,2,nm).transpose(0,1,3,2,4).reshape(nt*4,nm*nm)
    for lag in range(band):
        m=n-lag
        pair=(x[lag:,:,:,None]*x[:m,:,None,:]).reshape(m,-1)
        vals=(pair@g).reshape(m,nm,nm)
        row,col=np.tril_indices(nm) if lag==0 else np.indices((nm,nm)).reshape(2,-1)
        ab[(lag*nm+row-col)[:,None],col[:,None]+nm*np.arange(m)]=vals[:,row,col].T
    L=cholesky_banded(ab,lower=True)
    D=Y[:,drop:].transpose(1,0,2).reshape(n*nm,-1).copy()
    if observed is not None:
        z=(J@(observed-y)[:,:,None]).reshape(nt,2,nm)
        D[:,-1]+=(W@z[:,0]+delta@z[:,1]).reshape(-1)
    def correct(z):
        d=.1*np.exp(LOG20*(B@z[:4]))
        r=D@np.r_[d,1-z[4:],1.]
        v=cho_solve_banded((L,True),r).reshape(-1,nm)
        rhs=np.concatenate([W.T@v,delta.T@v],axis=1)
        return (rhs[:,None,:]@J)[:,0]
    return solve_banded((len(L)-1,0),L,D)/np.sqrt(2*nx),correct


def fit(y,tau,iota,mask,fno,modes=12,nq=6,sqrt=True,drop=0,prior=5e-5,cycles=2):
    obs=[(yy[mm],tt[mm],ii) for yy,tt,ii,mm in zip(y,tau,iota,mask)]
    raw=[matrices(*o,modes,nq,sqrt) for o in obs]
    result=estimate(np.vstack([whiten(r,fno,drop) for r in raw]),fno,prior)
    calls=[result.nfev]
    for cycle in range(cycles):
        if not cycle:
            z=obs
        else:
            z=[(v[0]-cor(result.x),v[1],v[2]) for v,cor in zip(obs,corrections)]
            raw=[matrices(*o,modes,nq,sqrt) for o in z]
        blocks,corrections=zip(*[local(*o,r,result.x,nq,drop,v[0]) for o,r,v in zip(z,raw,obs)])
        result=estimate(np.vstack(blocks),fno,prior)
        calls.append(result.nfev)
    result.stage_calls=calls
    result.total_nfev=sum(calls)
    return result
