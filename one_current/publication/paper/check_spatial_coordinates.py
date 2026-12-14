"""Check the change of basis in the article (Appendix D, Eq. 21a) in float64.
This is an algebraic check. It needs neither saved coefficients nor observations.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import BarycentricInterpolator

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'pinn_improvement/precision'))
from field import operators

n = 26
x, dx, dxx, Q, P, modal_from_nodal = operators(n)
j = np.arange(1, n + 1)
np.testing.assert_allclose(x,(1-np.cos(np.pi*j/(n+1)))/2,atol=2e-16)
# Interior Lobatto points are roots of U_n. A common factor cancels from these weights.
weights = (-1.)**(j-1) * np.sin(j * np.pi/(n + 1))**2
lagrange = BarycentricInterpolator(x, np.eye(n), wi=weights)
edges = np.linspace(0.,1.,291)
L = lagrange(edges)
assert L.shape == P.shape == (291,26)
np.testing.assert_allclose(L, P, rtol=0, atol=1e-12)
print("max absolute matrix-entry difference at bin edges:", np.max(np.abs(L-P)))
print("max absolute matrix-entry difference for the first derivative at interior nodes:",np.max(np.abs(lagrange.derivative(x)-dx)))
print("wall distance and center spacing (micrometers):", 580*x[0], 580*(x[13]-x[12]))
