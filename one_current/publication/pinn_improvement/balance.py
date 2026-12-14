"""Integral-balance initialization for the paired native 290-grid PINN.

Only corrected noisy concentrations, their sampling metadata and a frozen
inverse prediction enter the fit. No truth coefficients or clean data here.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import numpy as np
from scipy.optimize import least_squares
import baseline

MODES = 8
NODES = 401
PRIOR = 0.001
LOG20 = np.log(20.)
RHO = np.array([.084741,.218525,.431779,.698133])
MASS = .28709 * 3000
log = []


def basis(c):
    u = np.clip(c / 2., 0., 1.)
    return np.stack(((1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3), -1)


def solvent(c):
    return 1000 + 1500 * (basis(c) @ RHO) - MASS * c


def alpha(c):
    u = np.clip(c / 2., 0., 1.)
    dc = 2250 * (np.stack(((1-u)**2, 2*u*(1-u), u*u), -1) @ np.diff(RHO))
    return 1 + c * (MASS - dc) / solvent(c)


def primitive(delta):
    return np.concatenate([np.zeros_like(delta[:1]), np.cumsum(delta, axis=0)])


def block(c, times, current):
    """Return P,T,h such that the centered cumulative residual is P d + T(1-b) - h."""
    nt, nx = c.shape
    # Projection onto the conserved mean applies here only. Both field nets
    # subsequently see all unmodified noisy observations.
    c = c + (1 - c.mean(axis=1, keepdims=True))
    faces = .5 * (c[:, :-1] + c[:, 1:])
    x = np.arange(1, nx) / nx
    psi = np.sin(np.pi * np.arange(1, MODES+1)[:, None] * x)
    salt = np.cumsum(c, axis=1)[:, :-1] / nx
    solv = np.cumsum(solvent(c), axis=1)[:, :-1] / nx
    ratio = faces / solvent(faces)
    cv_dt = -.5 * (ratio[1:] + ratio[:-1]) * np.diff(solv, axis=0)
    h = (salt + primitive(cv_dt)) @ psi.T / nx
    # Midpoint quadrature of dF = alpha(c) d(c) dc at interior faces.
    # Linear interpolation on 401 knots makes repeated Jacobians inexpensive.
    pos = np.clip(faces / 2, 0, 1) * (NODES-1)
    index = np.minimum(pos.astype(int), NODES-2)
    frac = pos - index
    jj = (index + NODES * np.arange(nt)[:, None]).ravel()
    delta = np.diff(c, axis=1) * alpha(faces)
    P = np.empty((nt, MODES, NODES))
    for m, test in enumerate(psi):
        coeff = delta * test
        left = np.bincount(jj, (coeff * (1-frac)).ravel(), minlength=nt*NODES)
        right = np.bincount(jj+1, (coeff * frac).ravel(), minlength=nt*NODES)
        P[:,m] = (left + right).reshape(nt, NODES)
    T = 1.25 * current / nx * (psi @ basis(faces))
    dt = np.diff(times)[:,None,None]
    def integrate(A):
        return primitive(.5 * dt * (A[1:] + A[:-1]))
    # Remove the arbitrary time-integration constant separately for each mode.
    # Normalize per trajectory so that long series do not dominate the objective.
    scale = (times[-1] - times[0]) * abs(current) * np.sqrt(nt * MODES)
    assert scale > 0
    def center(A):
        return ((A-A.mean(axis=0)) / scale).reshape(nt*MODES, -1)
    return center(integrate(P)), center(integrate(T)), center(h).ravel()


def system(y, tau, iota, mask, fno):
    products = [block(c[m], t[m], ii) for c,t,ii,m in zip(y,tau,iota,mask)]
    P,T,h = [np.concatenate(group, axis=0) / np.sqrt(len(products)) for group in zip(*products)]
    B = basis(np.linspace(0., 2., NODES))
    def diffusivity(z):
        return .1 * np.exp(LOG20 * (B @ z[:4]))
    def residual(z):
        return np.r_[P @ diffusivity(z) + T @ (1-z[4:]) - h, PRIOR * (z - fno)]
    def jac(z):
        return np.vstack([np.column_stack([P @ ((LOG20*diffusivity(z))[:,None]*B), -T]), PRIOR*np.eye(8)])
    return residual, jac


def initialize(mid, k, y, tau, iota, mask, fno):
    residual, jac = system(y,tau,iota,mask,fno)
    opt = least_squares(residual, fno, jac=jac, bounds=(0.,1.), max_nfev=80,
                        gtol=1e-12, ftol=1e-11, xtol=1e-11)
    log.append(dict(material_id=mid, currents=k, nfev=opt.nfev, njev=opt.njev,
                    status=opt.status, initial=float(np.linalg.norm(residual(fno))),
                    final=float(np.linalg.norm(opt.fun)), current_values=json.dumps(iota.tolist())))
    assert log[-1]['final'] <= log[-1]['initial'] + 1e-12
    return opt.x


if __name__ == "__main__":
    baseline.run("balance_joint", initialize)
    baseline.write_rows(baseline.ROOT / "balance_joint" / "prefit.csv", log)
