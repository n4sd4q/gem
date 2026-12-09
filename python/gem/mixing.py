'''
Mixing of the self-energy parameters (Lambda, R) between iterations of the ghost-GA loop.

The loop stays in the user script. One iteration maps the parameters x = (Lambda, R) of all
fragments to new ones G(x) (``solve_qp``, ``update_hybridization``, ``solve_impurity``,
``update_self_energy``); a mixer then chooses the parameters of the next iteration from x and G(x)::

    mixer = AndersonMixer(beta=0.5)
    for it in range(itmax):
        mixer.save(fragments)              # x
        ...                                # one iteration: F.Lambda, F.R <- G(x)
        if converged:
            break                          # keep G(x), consistent with the last embedding solve
        mixer.mix(fragments)               # F.Lambda, F.R <- parameters of the next iteration

``LinearMixer`` takes x + beta (G(x) - x). ``AndersonMixer`` extrapolates from the last few
iterations and needs far fewer of them, most of all near a transition where the linear map
slows down. The fragments are replicated on every MPI rank, and so is the mixing.
'''

import numpy as np


def pack_parameters(fragments):
    '''
    Lambda and R of all fragments as one real vector (real and imaginary parts of the entries).
    '''
    z = np.concatenate([np.concatenate([np.ravel(F.Lambda), np.ravel(F.R)]) for F in fragments])
    return np.ascontiguousarray(z, dtype=np.complex128).view(np.float64)


def unpack_parameters(x, fragments):
    '''
    Inverse of :func:`pack_parameters`: write Lambda (made Hermitian) and R back into the
    fragments, as real arrays if they were real.
    '''
    z, pos = np.ascontiguousarray(x).view(np.complex128), 0
    for F in fragments:
        lam = z[pos:pos + F.Lambda.size].reshape(F.Lambda.shape); pos += F.Lambda.size
        r = z[pos:pos + F.R.size].reshape(F.R.shape); pos += F.R.size
        lam = (lam + lam.conj().T) / 2
        F.Lambda = lam if np.iscomplexobj(F.Lambda) else lam.real.copy()
        F.R = r.copy() if np.iscomplexobj(F.R) else r.real.copy()


class LinearMixer:
    '''
    Linear mixing: the next parameters are x + beta (G(x) - x).

    :param beta: float, optional. Weight of the new parameters G(x) (default: 0.5).
    '''

    def __init__(self, beta=0.5):
        if not 0.0 < beta <= 1.0:
            raise ValueError("beta must be in (0, 1]")
        self.beta = beta
        self.x = None

    def save(self, fragments):
        '''Store the parameters x the iteration starts from.'''
        self.x = pack_parameters(fragments)

    def residual(self, fragments):
        '''Largest change |G(x) - x| of a parameter in the last iteration.'''
        return np.abs(pack_parameters(fragments) - self.x).max()

    def mix(self, fragments):
        '''Replace G(x), now in the fragments, with the parameters of the next iteration.'''
        if self.x is None:
            raise RuntimeError("call save() before the iteration")
        unpack_parameters(self._next(self.x, pack_parameters(fragments)), fragments)

    def _next(self, x, gx):
        return x + self.beta * (gx - x)


class AndersonMixer(LinearMixer):
    '''
    Anderson acceleration of the fixed point x = G(x) (type II, Walker and Ni, SIAM J. Numer.
    Anal. 49, 1715 (2011)). With f = G(x) - x, the next parameters are
    x + beta f - (dX + beta dF) gamma, where gamma is the least-squares fit of f by the
    differences dF of the last ``history`` residuals and dX are those of x. Near a transition
    the map is nearly singular and the extrapolation can run away: the history is then dropped
    whenever the residual grows ``restart`` times above the smallest one seen.

    :param beta: float, optional. Weight of the new parameters, as in linear mixing (default: 0.5).
    :param history: int, optional. Number of past iterations used (default: 6).
    :param restart: float, optional. Growth of the residual that drops the history (default: 10).
    '''

    def __init__(self, beta=0.5, history=6, restart=10.0):
        super().__init__(beta)
        self.history, self.restart = history, restart
        self.reset()

    def reset(self):
        '''Forget the past iterations, for instance before a new point of a parameter sweep.'''
        self.dx, self.df, self.x_last, self.f_last, self.best = [], [], None, None, np.inf

    def _next(self, x, gx):
        f = gx - x
        norm = np.linalg.norm(f)
        if norm > self.restart * self.best:          # running away: start again from here
            self.dx, self.df, self.x_last = [], [], None
        self.best = min(self.best, norm)
        if self.x_last is not None:
            self.dx = (self.dx + [x - self.x_last])[-self.history:]
            self.df = (self.df + [f - self.f_last])[-self.history:]
        self.x_last, self.f_last = x, f
        step = x + self.beta * f
        if self.df:
            dF, dX = np.array(self.df).T, np.array(self.dx).T
            gamma = np.linalg.lstsq(dF, f, rcond=1e-10)[0]
            step = step - (dX + self.beta * dF) @ gamma
        return step
