'''
Mixers of gem.mixing on a linear fixed-point map with the structure of a ghost-GA iteration:
Lambda -> L* + M (Lambda - L*) M^T keeps Lambda Hermitian, R -> R* + N (R - R*), and the slowest
mode contracts by 0.97 per iteration, as near a transition.
'''

import numpy as np
from types import SimpleNamespace

from gem.mixing import LinearMixer, AndersonMixer

rng = np.random.default_rng(7)
nbath, nimp = 4, 2


def orthogonal(n):
    return np.linalg.qr(rng.normal(size=(n, n)))[0]


Q, P = orthogonal(nbath), orthogonal(nbath)
M = Q @ np.diag(np.sqrt(np.linspace(0.5, 0.97, nbath))) @ Q.T
N = P @ np.diag(np.linspace(0.3, 0.97, nbath)) @ P.T
L_star = rng.normal(size=(nbath, nbath)) + 1j * rng.normal(size=(nbath, nbath))
L_star = (L_star + L_star.conj().T) / 2
R_star = rng.normal(size=(nbath, nimp)) + 1j * rng.normal(size=(nbath, nimp))


def iteration(fragments):
    '''One step of the map, in place, as the ghost-GA updates overwrite F.Lambda and F.R.'''
    for F in fragments:
        F.Lambda = L_star + M @ (F.Lambda - L_star) @ M.T
        F.R = R_star + N @ (F.R - R_star)


def solve(mixer, tol=1e-10, itmax=5000):
    fragments = [SimpleNamespace(Lambda=np.zeros((nbath, nbath), complex),
                                 R=np.zeros((nbath, nimp), complex))]
    for it in range(1, itmax + 1):
        mixer.save(fragments)
        iteration(fragments)
        if mixer.residual(fragments) < tol:
            return it, fragments[0]
        mixer.mix(fragments)
    raise AssertionError(f"{type(mixer).__name__} did not converge")


it_linear, F = solve(LinearMixer(beta=1.0))
assert np.allclose(F.Lambda, L_star, atol=1e-8) and np.allclose(F.R, R_star, atol=1e-8)

it_anderson, F = solve(AndersonMixer(beta=1.0))
assert np.allclose(F.Lambda, L_star, atol=1e-8) and np.allclose(F.R, R_star, atol=1e-8)
assert np.allclose(F.Lambda, F.Lambda.conj().T)
print(f"iterations: linear {it_linear}, Anderson {it_anderson}")
assert it_anderson < it_linear / 5

# real parameters stay real
F = SimpleNamespace(Lambda=np.eye(2), R=np.ones((2, 1)))
mixer = LinearMixer(beta=0.5)
mixer.save([F])
F.Lambda, F.R = 3 * np.eye(2), np.zeros((2, 1))
mixer.mix([F])
assert F.Lambda.dtype == np.float64 and F.R.dtype == np.float64
assert np.allclose(F.Lambda, 2 * np.eye(2)) and np.allclose(F.R, 0.5)
