"""Validation-only checks for the conservative simultaneous collocation model.

Run standalone. Verifies directional derivatives, the linearized solve, the
measurement projection and total flux via independent spatial quadrature.
"""
import field as f
from field import np
import experiment
from numpy.polynomial import Chebyshev, Polynomial
from numpy.polynomial.legendre import leggauss

N, A, EXTRA, SUB, ORDER = 26,1.5,32,1,4

def norm(x):
    return float(np.max(abs(x)))

def rel(dx, ref):
    return norm(dx-ref)/max(1e-15,norm(ref))

def tangent(z,co,current,theta):
    # Directional test at a nonzero-residual starting field.
    R,J,H,pm,T=f.system(z,co,current,theta,A)
    def apply(dz,dth):
        value=(J@dz[...,None])[...,0]+T@dth
        for i in range(1,ORDER+1):
            past=dz[:-i]*pm[:-i]*co[i:,i,None]
            value[i:]+=(H[i:]@past[...,None])[...,0]
        return value
    rng=np.random.default_rng(102)
    dz=rng.normal(size=z.shape)
    dth=rng.normal(size=8)
    dz*=np.minimum(1.,np.max(np.abs(z),axis=1,keepdims=True))
    dz*=.02
    az,at=apply(dz,dth*0),apply(dz*0,dth)
    eps=1e-5
    def r(u,t):return f.system(u,co,current,t,A)[0]
    fz=(r(z+eps*dz,theta)-r(z-eps*dz,theta))/(2*eps)
    ft=(r(z,theta+eps*dth)-r(z,theta-eps*dth))/(2*eps)
    F,DF=f.obs(z,A,True)
    fo=(f.obs(z+eps*dz,A)-f.obs(z-eps*dz,A))/(2*eps)
    U,_=f.linearize(z,co,current,theta,A)
    block=norm(R+apply(U@np.r_[1,dth],dth))
    return dict(dz_rel=rel(fz,az),dtheta_rel=rel(ft,at),
                dobservation_rel=rel(fo,(DF@dz[...,None])[...,0]),linear_defect=block)

def bdf(times):
    # Derivative of the Lagrange interpolant at the latest time.
    t=times-times[-1]
    return np.array([(Polynomial.fromroots(np.delete(t,j))/np.prod(t[j]-np.delete(t,j))).deriv()(0.)
                     for j in range(len(t))])

def trial(z,nodes,x):
    # Recover the spectral function independently of the differentiation matrices.
    p=Chebyshev.fit(nodes,z,len(nodes)-1,domain=[0.,1.])
    b=np.tanh(p(x)/A)
    u=(1-b*b)*p.deriv()(x)
    v=(1-b*b)*(p.deriv(2)(x)-2*b*p.deriv()(x)**2/A)
    l=x*(1-x)
    return l*A*b,1+(1-2*x)*A*b+l*u,-2*A*b+2*(1-2*x)*u+l*v

def law(c,theta):
    B=lambda a: (1-c/2)**3*a[0]+3*(1-c/2)**2*c/2*a[1]+3*(1-c/2)*(c/2)**2*a[2]+(c/2)**3*a[3]
    r=np.array([.084741,.218525,.431779,.698133])
    s=1000+1500*B(r)-861.27*c
    dr=np.diff(r)
    sp=2250*((1-c/2)**2*dr[0]+(1-c/2)*c*dr[1]+(c/2)**2*dr[2])-861.27
    return s,sp,.1*20**B(theta[:4]),1.25*B(theta[4:])-.25

def flux(z,current,theta,times,ix):
    # Reconstruct v directly from the solvent equation (sv)_x = -s'(c)c_t.
    nodes=(1-np.cos(np.pi*np.arange(1,N+1)/(N+1)))/2
    points=np.r_[nodes,np.linspace(0,1,51)]
    q,w=leggauss(64)
    xx=points[:,None]*(q+1)/2
    ww=points[:,None]*w/2
    grid_res=[]
    err=0.
    obs_err=0.
    for j in ix[1:]:
        weights=bdf(times[j-ORDER:j+1])
        st=z[j-ORDER-1:j]
        m,c,cx=trial(st[-1],nodes,points)
        mt=weights@np.array([trial(row,nodes,points)[0] for row in st])
        cquad=np.stack([trial(row,nodes,xx)[1] for row in st])
        ct=np.einsum("t,tij->ij",weights,cquad)
        s,sp,d,tp=law(c,theta)
        vel=-(law(cquad[-1],theta)[1]*ct*ww).sum(axis=1)/s
        alpha=1-c*sp/s
        J=-d*alpha*cx+current*tp+c*vel
        err=max(err,norm(((mt+J-current)/alpha)[:N]))
        grid_res.append(((mt+J-current)/current)[N:])
        if j==ix[-1]:
            g,gw=leggauss(15)
            gx=(np.arange(290)[:,None]+.5+.5*g)/290
            binavg=trial(st[-1],nodes,gx)[1]@(gw*.5)
            obs_err=norm(binavg-f.obs(st[-1:],A)[0])
    return err,obs_err,norm(np.array(grid_res)),float(np.mean(np.square(grid_res))**.5)

def main():
    cohort=experiment.cohort("val")
    i=list(cohort[0]).index(31)
    mid,data,dt,_=experiment.read("val",i)
    start=cohort[-1][3][i]
    t,ix0,co=f.mesh(EXTRA,SUB,ORDER,dt)
    theta,pred,hist,traj=f.fit(data,dt,start,n=N,a=A,extra=EXTRA,sub=SUB,order=ORDER)
    print("Validation material",mid,"currents",len(traj))
    for z,io,y,ix in traj:
        z0=f.initial(y,t[:len(z)+1],ix,N,A)
        tests=tangent(z0,co[:len(z)],io,start)
        assert max(tests.values())<2e-6,tests
        residual=norm(f.system(z,co[:len(z)],io,theta,A)[0])
        inventory=norm(f.obs(z,A).mean(axis=1)-1)
        total,binerr,peak,rms=flux(z,io,theta,t,ix)
        print("current",io,tests,dict(final_residual=residual,inventory=inventory,
              independently_integrated_flux_residual=total,bin_average_discrepancy=binerr,
              uniform_grid_peak_fraction_of_current=peak,uniform_grid_rms_fraction_of_current=rms))
        assert residual<1e-7 and inventory<1e-13 and binerr<1e-10
        assert total<1e-4, total

if __name__=='__main__': main()
