"""All-at-once weak transport regression, without forward solves.
The observations provide weak salt and solvent balances, each projected on
interior sine tests. A diffusion-based covariance proxy weights moments.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from functools import lru_cache
from scipy.optimize import least_squares

RHO = np.array([.084741,.218525,.431779,.698133])
MASS = .28709 * 3000
LOG20=np.log(20.0)
def basis(c):
    u = np.clip(c/2.,0.,1.)
    return np.stack(((1-u)**3,3*u*(1-u)**2,3*u*u*(1-u),u**3),-1)


def solvent(c):
    return 1000 + 1500 * (basis(c) @ RHO) - MASS * c


def alpha(c):
    u = np.clip(c/2.,0.,1.)
    dc = 2250 * (np.stack(((1-u)**2,2*u*(1-u),u*u),-1) @ np.diff(RHO))
    return 1 + c*(MASS-dc)/solvent(c)


N = 24
K = np.arange(N)
ANGLES = np.pi*(K+.5)/N
NODES = 1 + np.cos(ANGLES)
B = basis(NODES)
CHEB = np.cos(K[:,None]*ANGLES[None,:]) * (2/N)
CHEB[0] *= .5
ALPHA0 = alpha(np.array(1.))


@lru_cache(maxsize=256)
def quad(tau, nq, sqrt):
    # Local polynomial interpolation on each interval plus Gauss quadrature
    # for both dt and the path integral ratio d(solvent inventory).
    times = np.array(tau)
    t = np.sqrt(times) if sqrt else times
    n = len(t)
    r = min(n,nq)
    idx = np.clip(np.arange(n-1)-(r-2)//2, 0,n-r)[:,None]+np.arange(r)
    lo,dt = t[:-1,None],np.diff(t)[:,None]
    pts = (t[idx]-lo)/dt
    mat = np.linalg.inv(np.polynomial.polynomial.polyvander(pts,r-1))
    s,w=np.polynomial.legendre.leggauss(r+1)
    s=(s+1)*.5
    w=w*.5
    poly = np.polynomial.polynomial.polyvander(s,r-1)
    der = np.zeros_like(poly)
    der[:,1:] = poly[:,:-1]*np.arange(1,r)
    interp,grad = poly@mat,der@mat
    if sqrt == 2:
        # At startup the integral of a boundary layer scales with tau.
        # Enforce d/d sqrt(tau) = 0 for all spatial moments at tau=0.
        powers=np.r_[0,np.arange(2,r+1)]
        edge=idx[:,0]==0
        ts=t[idx[edge]]/t[r-1]
        inv=np.linalg.inv(ts[:,:,None]**powers)
        xe=(lo[edge]+dt[edge]*s[None])/t[r-1]
        interp[edge]=(xe[:,:,None]**powers)@inv
        grad[edge]=((xe[:,:,None]**(powers-1))*powers)@inv*(dt[edge]/t[r-1])[:,:,None]
    tscale = 2*(lo+dt*s[None]) if sqrt else 1
    weights = np.einsum('tki,tk->ti',interp, w*dt*tscale)
    W = np.zeros((n-1,n))
    W[np.arange(n-1)[:,None],idx] = weights
    path = np.einsum('tki,k,tkj->tij',interp,w,grad)
    return idx,path,W


def matrices(y,times,current,modes=8,nq=5,sqrt=False):
    nt,nx=y.shape
    assert nt>=2 and times[0]==0 and np.all(np.diff(times)>0)
    c=y.astype(float)
    c += 1-c.mean(axis=1,keepdims=True)
    c[0]=1.
    f=.5*(c[:,1:]+c[:,:-1])
    k=np.pi*np.arange(1,modes+1)
    psi=np.sin(k[:,None]*np.arange(1,nx)/nx)
    dsalt=np.cumsum(c-1.,axis=1)[:,:-1]/nx
    dsolv=np.cumsum(solvent(c)-solvent(np.array(1.)),axis=1)[:,:-1]/nx
    ratio=f/solvent(f)
    idx,path,W=quad(tuple(times),nq,sqrt)
    ds=np.zeros_like(dsalt[1:])
    for i in range(idx.shape[1]):
        for j in range(idx.shape[1]):
            ds += ratio[idx[:,i]]*(dsolv[idx[:,j]]-dsolv[:-1])*path[:,i,j,None]
    target=((np.diff(dsalt,axis=0)-ds)@psi.T)/nx
    deltas=alpha(f)*np.diff(c,axis=1)
    poly=np.polynomial.chebyshev.chebvander(f-1,N-1)
    P=(psi@(deltas[:,:,None]*poly))@CHEB
    T=(1.25*current/nx)*(psi@basis(f))
    Z=np.concatenate([P,T],axis=-1).transpose(1,0,2)
    Y=np.concatenate((W@Z,-target.T[:,:,None]),axis=-1)
    return Y,k,W


def whiten(raw,fno,drop=1,whiten=True,extra=0,modes=None):
    # Local linearization about c=1: a cosine mode of additive field noise
    # contributes alpha(1) / k * (difference + D(1) k^2 quadrature).
    Y,k,W=raw
    if modes:
        Y,k=Y[:modes],k[:modes]
    drop=min(drop,len(W)-1)
    Y=Y[:,drop:]
    if not whiten:
        return np.cumsum(Y,axis=1).reshape(-1,Y.shape[-1])
    d0=.1*np.exp(LOG20*(np.array([1,3,3,1])@fno[:4])/8.)
    delta=np.diff(np.eye(W.shape[1]),axis=0)
    L=delta[None,:,1:]+(d0*k[:,None,None]**2)*W[None,:,1:]
    L=L[:,drop:]
    cov=L@L.transpose(0,2,1)
    cov+=extra*np.eye(L.shape[1])
    A=np.linalg.cholesky(cov)
    result=np.linalg.solve(A,Y)*k[:,None,None]/ALPHA0
    return result.reshape(-1,result.shape[-1])


def estimate(M,fno,prior=1e-4):
    mat=np.vstack([M,np.zeros((max(0,M.shape[1]-M.shape[0]),M.shape[1]))])
    R=np.linalg.qr(mat, mode='r')
    def residual(z):
        d=.1*np.exp(LOG20*(B@z[:4]))
        return np.r_[R@np.r_[d,1-z[4:],1.],prior*(z-fno)]
    def jac(z):
        d=.1*np.exp(LOG20*(B@z[:4]))
        return np.vstack([np.column_stack([R[:,:N]@((LOG20*d)[:,None]*B),-R[:,N:N+4]]),prior*np.eye(8)])
    return least_squares(residual,fno,jac=jac,bounds=(0.,1.),max_nfev=200,
                         gtol=1e-15,ftol=1e-11,xtol=1e-11)


def fit(y,tau,iota,mask,fno,modes=8,nq=6,sqrt=True,drop=0,prior=1e-4,extra=0):
    raw=[matrices(yy[mm],tt[mm],ii,modes,nq,sqrt) for yy,tt,ii,mm in zip(y,tau,iota,mask)]
    M=np.vstack([whiten(r,fno,drop,True,extra) for r in raw])
    return estimate(M,fno,prior)
