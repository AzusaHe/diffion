"""Conservative simultaneous inverse collocation. Float64, no time marching of a nonlinear forward model."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy.optimize import lsq_linear
from functools import lru_cache

LOG20=np.log(20.)
rho=np.array([.084741,.218525,.431779,.698133])
r2=np.diff(rho,2)
r3=1125.*np.diff(rho,3)[0]
def basis(u):
    q=1-u
    return np.stack([q**3,3*u*q*q,3*q*u*u,u**3],axis=-1)

def model(c,theta):
    cc=np.clip(c,0,2)
    u=cc/2
    B=basis(u)
    B1=1.5*np.stack(((1-u)**2,2*u*(1-u),u*u),-1)
    s=1000.+1500.*(B@rho)-861.27*cc
    sp=1500.*(B1@np.diff(rho))-861.27
    spp=2250.*(r2[0]+np.diff(r2)[0]*u)
    d=.1*np.exp(LOG20*(B@theta[:4]))
    h=1.25*(1-B@theta[4:])
    den=s-cc*sp
    active=((c>=0)&(c<=2)).astype(float)
    da=active*d*LOG20*(B1@np.diff(theta[:4]))
    ha=-1.25*active*(B1@np.diff(theta[4:]))
    inv=s/den
    g=cc/den
    inva=active*(sp/den+g*spp*inv)
    ga=active*(1/den+g*g*spp)
    return B,d,da,h,ha,inv,inva,g,ga,spp,active*r3

@lru_cache(None)
def operators(n):
    # Spatial Fourier features cos(k arccos(2x-1)). Work in equivalent nodal coordinates.
    x=-np.cos(np.pi*np.arange(1,n+1)/(n+1))
    C=np.eye(n)
    V=ch.chebvander(x,n-1)
    inv=np.linalg.inv(V)
    dx=ch.chebval(x,ch.chebder(C,scl=2.)).T@inv
    dxx=ch.chebval(x,ch.chebder(C,m=2,scl=2.)).T@inv
    xb=np.linspace(-1,1,291)
    P=ch.chebvander(xb,n-1)@inv
    # Antiderivative of the interpolant. Endpoint integrand is zero by construction.
    C2=ch.chebint(np.eye(n+2),lbnd=-1,scl=.5)
    Q=ch.chebval(x,C2).T@np.linalg.inv(ch.chebvander(np.r_[-1,x,1],n+1))[:,1:-1]
    return (x+1)*.5,dx,dxx,Q,P,inv

def act(u,a):
    if not a:return u,np.ones_like(u),np.zeros_like(u),np.zeros_like(u)
    t=np.tanh(u/a)
    p=1-t*t
    return a*t,p,-2*t*p/a,(6*t*t-2)*p/a**2

def spatial(z,a):
    n=z.shape[1]
    x,X,XX,_,_,_=operators(n)
    u,v=z@X.T,z@XX.T
    b,p,q,r=act(z,a)
    l=x*(1-x)
    dl=1-2*x
    m=l*b
    c=1+dl*b+l*p*u
    cx=-2*b+2*dl*p*u+l*(q*u*u+p*v)
    pm=l*p
    dc=pm[...,None]*X
    dcx=(2*dl*p+2*l*q*u)[...,None]*X+pm[...,None]*XX
    idx=np.arange(n)
    dc[:,idx,idx]+=dl*p+l*q*u
    dcx[:,idx,idx]+=-2*p+2*dl*q*u+l*(r*u*u+q*v)
    return m,c,cx,pm,dc,dcx

def obs(z,a,deriv=False):
    P=operators(z.shape[1])[4]
    x=np.linspace(0,1,291)
    v=z@P.T
    t=np.tanh(v/a) if a else v
    m=(x*(1-x))*(a*t if a else t)
    c=1+290*np.diff(m,axis=1)
    if not deriv:return c
    p=290*x*(1-x)*((1-t*t) if a else np.ones_like(t))
    return c,np.diff(p[...,None]*P,axis=1)

@lru_cache(None)
def mesh(extra,sub,order,dt):
    # A graded sequence resolves the startup flux change even when the first image is late.
    t=[0.]
    ix=[0]
    for k in range(150):
        count=max(sub,round(extra/(1+k)**1.4))
        y=np.arange(1,count+1)/count
        if k==0:y=y**3
        t.extend(k+y)
        ix.append(len(t)-1)
    t=np.array(t)*dt
    co=np.zeros((len(t)-1,order+1))
    for j in range(1,len(t)):
        m=min(order,j)
        dt0=t[j]-t[j-1]
        pos=(t[j-np.arange(m+1)]-t[j])/dt0
        co[j-1,:m+1]=np.linalg.solve(np.vander(pos,increasing=True).T,np.eye(m+1)[1])/dt0
    return t,np.array(ix),co

def backward(m,co):
    result=m*co[:,0,None]
    for i in range(1,co.shape[1]):
        result[i:]+=co[i:,i,None]*m[:-i]
    return result

def system(z,co,current,theta,a):
    """PDE residual, Jacobian with respect to present preactivation, M_t, parameters."""
    n=z.shape[1]
    Q=operators(n)[3]
    m,c,cx,pm,dc,dcx=spatial(z,a)
    mt=backward(m,co)
    B,d,da,h,ha,inv,inva,g,ga,spp,sppp=model(c,theta)
    aux=(spp*cx*mt)@Q.T
    R=mt-d*cx-current*inv*h+g*aux
    dth=np.concatenate([(-LOG20*d*cx)[...,None]*B,(1.25*current*inv)[...,None]*B],axis=2)
    dc0=ga*aux-da*cx-current*(inva*h+inv*ha)
    J=dc0[...,None]*dc-d[...,None]*dcx
    G=g[...,None]*Q
    J+=G@((mt*sppp*cx)[...,None]*dc+(mt*spp)[...,None]*dcx)
    H=G*(spp*cx)[:,None,:]+np.eye(n)
    J+=H*(pm*co[:,:1])[:,None,:]
    return R,J,H,pm,dth

def linearize(z,co,current,theta,a):
    # Solve the block lower triangular linearization against 9 RHS at once.
    # Column zero enforces physics at fixed theta, columns 1..8 span the tangent space.
    R,J,H,pm,dth=system(z,co,current,theta,a)
    U=np.concatenate((-R[...,None],-dth),axis=-1)
    dm=np.zeros_like(U)
    for i in range(len(z)):
        p=min(i,co.shape[1]-1)
        hist=co[i,1:p+1]@dm[i-p:i][::-1].reshape(p,z.shape[1]*9)
        U[i]=np.linalg.solve(J[i],U[i]-H[i]@hist.reshape(z.shape[1],9))
        dm[i]=U[i]*pm[i,:,None]
    return U,np.max(abs(R))

def initial(y,times,ix,n,a):
    # Initialize from an unregularized projection of native bin averages. No measured frame is removed.
    P=operators(n)[4]
    x=np.linspace(0,1,291)
    AA=290*np.diff((x*(1-x))[:,None]*P,axis=0)
    v=(y-1)@np.linalg.pinv(AA).T
    v[0]=0.
    if a:v=a*np.arctanh(np.clip(v/a,-.97,.97))
    return np.stack([np.interp(times[1:],times[ix],u) for u in v.T],axis=1)

def reduce(z,y,ix,U,a):
    c,jc=obs(z[ix[1:]-1],a,True)
    # Square root least squares reduction via the per-trajectory normal products.
    mat=jc@U[ix[1:]-1]
    mat[:,:,0]+=c-y[1:]
    M=mat.reshape(-1,9)
    return M.T@M

def bounded(G,theta,start,ridge):
    # Small bounded least-squares problem on the 8 material parameters.
    d=np.column_stack((theta-start,np.eye(8)))
    G=G+ridge**2*d.T@d
    eig,V=np.linalg.eigh(G)
    L=np.sqrt(np.maximum(eig,0.))[:,None]*V.T
    return lsq_linear(L[:,1:],-L[:,0],bounds=(-theta,1-theta),method="bvls",tol=1e-13).x

def fit(data,dt,start,n=26,a=1.5,extra=32,sub=1,order=4,ridge=.003,iters=10):
    tt,ix0,co=mesh(extra,sub,order,dt)
    theta=start.copy()
    trajectories=[]
    for current,y in data:
        ix=ix0[:len(y)]
        times=tt[:ix[-1]+1]
        z=initial(y,times,ix,n,a)
        trajectories.append((z,current,y,ix))
    history=[]
    for step in range(iters):
        G=np.zeros((9,9))
        updates=[]
        pde=0.
        for z,current,y,ix in trajectories:
            U,r=linearize(z,co[:len(z)],current,theta,a)
            G+=reduce(z,y,ix,U,a)
            updates.append(U)
            pde=max(pde,r)
        delta=bounded(G,theta,start,ridge)
        history.append([step,pde,max(abs(delta)),G[0,0]])
        theta=np.clip(theta+delta,0,1)
        for U,(z,current,y,ix) in zip(updates,trajectories):
            z+=U@np.r_[1.,delta]
        if pde<1e-7 and max(abs(delta))<1e-6:break
    pred=[np.vstack((np.ones(290),obs(z[ix[1:]-1],a))) for z,_,_,ix in trajectories]
    return theta,pred,history,trajectories
