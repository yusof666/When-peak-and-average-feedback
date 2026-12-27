"""Exact certificates for limited feedback. All costs are per population in expectation
over the protocol, except the separate fixed-depth experiments. Python >=3.10.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from heapq import heapify, heappop, heappush
from itertools import combinations
from math import comb, lcm

ZERO, ONE = F(0), F(1)


@dataclass(frozen=True)
class Action:
    name: str
    cost: F
    overlap: F | None  # None = skip the special record


@dataclass(frozen=True)
class Task:
    m: int
    d: int
    B: int
    r: F

    def __post_init__(self):
        if not (2 <= self.B <= self.m and 1 <= self.d < self.m and self.r > 0):
            raise ValueError(self)

    @property
    def h(self):
        return self.m + 1 - self.B

    def quadratic(self, action):
        # Constant, linear, quadratic coefficients of the prior risk.
        m, d, B, r = self.m, self.d, self.B, F(self.r)
        if action.overlap is None:
            return (m + d*r*r - B, 2*d*r*(1-F(B,m)), -B*(d*r/m)**2)
        return (F(self.h), ZERO, -F(action.overlap))


SKIP = Action("skip", ZERO, None)


def huffman(weights):
    """Return a canonical optimal prefix code in input order. One leaf costs zero."""
    if not weights or min(weights) <= 0:
        raise ValueError(weights)
    tree = [(w, i, (i,)) for i, w in enumerate(weights)]
    heapify(tree)
    words = [''] * len(weights)
    new_id = len(words)
    while len(tree) > 1:
        a, _, left = heappop(tree)
        b, _, right = heappop(tree)
        for i in left:
            words[i] = '0' + words[i]
        for i in right:
            words[i] = '1' + words[i]
        heappush(tree, (a+b, new_id, left+right))
        new_id += 1
    return tuple(words)


def groups(m, h, covered):
    if not 1 <= h <= covered <= m:
        raise ValueError((m,h,covered))
    k, rem = divmod(covered-h, h)
    return (m-covered+h,) + (h,)*k + ((rem,) if rem else ())


def hull(points):
    """Lower convex hull of (overlap, expected bits)."""
    out = []
    for x, y in sorted(points):
        if out and out[-1][0] == x:
            continue
        while len(out) > 1:
            a,b = out[-2]
            c,d = out[-1]
            if (x-c)*(d-b) < (c-a)*(y-d):
                break
            out.pop()
        out.append((x, y))
    return tuple(out)


@lru_cache(None)
def single_actions(m, h):
    points = []
    for covered in sorted(set(range(h, m+1, h)) | {m}):
        weights = groups(m, h, covered)
        bits = sum(w*len(s) for w,s in zip(weights, huffman(weights)))
        points.append((F(covered,m), F(bits,m)))
    return (SKIP,) + tuple(Action(f"cover{int(m*q)}", cost, q) for q,cost in hull(points))


def feasible_vertices(actions, cap):
    """Simplex with a single expected length constraint, intersected on edges."""
    cap = F(cap)
    if cap < 0:
        raise ValueError(cap)
    low = [a for a in actions if a.cost <= cap]
    high = [a for a in actions if a.cost > cap]
    for a in low:
        yield ((a,ONE),)
        if a.cost == cap:
            continue
        for b in high:
            w = (cap-a.cost)/(b.cost-a.cost)
            yield ((a,1-w),(b,w))


@dataclass(frozen=True)
class Certificate:
    t: F                   # prior witnessing the lower bound
    lower: F
    upper: F
    policy: tuple          # (probability, action, posterior parameter)

    @property
    def cost(self):
        return sum(w*a.cost for w,a,_ in self.policy)

    @property
    def read(self):
        return sum((w for w,a,_ in self.policy if a.overlap is not None), ZERO)

    def record(self):
        return dict(t=str(self.t), lower=str(self.lower), upper=str(self.upper),
                    policy=[[str(w),a.name,str(t)] for w,a,t in self.policy if w])


def solve(task, actions, cap, steps=56):
    """Exact arithmetic; mix the two active policies bracketing a slope change.

    A tangent at u evaluates the actual error at average sign agreement delta.
    The weighted tangents certify an upper bound for every population.
    """
    vertices = list(feasible_vertices(actions,cap))
    if not vertices:
        raise ValueError("No feasible policy")
    coeffs = {a: task.quadratic(a) for a in actions}
    curves = [tuple(sum(w*coeffs[a][i] for a,w in v) for i in range(3)) for v in vertices]
    scale = lcm(*(c.denominator for curve in curves for c in curve))
    integer = [tuple(int(c*scale) for c in curve) for curve in curves]

    def active(u):
        x,y = u.numerator,u.denominator
        values = [(c*y*y + (b*y+a*x)*x, i) for i,(c,b,a) in enumerate(integer)]
        val,j = min(values)
        if x == 0:
            # At d*r^2=1 the skip and every read curve meet at zero.
            # Choose a zero-slope witness with minimum cost, so an irrelevant
            # message is never reported as necessary for saturation.
            j = min((i for v,i in values if v == val),
                    key=lambda i: (abs(integer[i][1]),
                                   sum(a.cost*w for a,w in vertices[i])))
        _,b,a = integer[j]
        return u, F(val, scale*y*y), F(b*y+2*a*x,scale*y), vertices[j]

    left, right = active(ZERO),active(ONE)
    if left[2] == 0:
        mix = [(ONE,left)]
    elif right[2] >= 0:
        mix = [(ONE,right)]
    else:
        assert left[2] > 0
        for _ in range(steps):
            p = active((left[0]+right[0])/2)
            if p[2] > 0:
                left = p
            else:
                right = p
        w = -right[2]/(left[2]-right[2])
        mix = [(w,left),(1-w,right)]
    t,lower,_,_ = max((p for _,p in mix),key=lambda p:p[1])
    policy = tuple((w*k,a,u) for w,(u,_,_,v) in mix for a,k in v if w*k)
    def risk(delta):
        return sum(w*(value+slope*(delta-u)) for w,(u,value,slope,_) in mix)
    cert = Certificate(t,lower,max(risk(-1),risk(1)),policy)
    assert sum(w for w,_,_ in policy) == 1 and cert.cost <= cap
    assert 0 <= cert.upper-cert.lower <= F(1,10**12), (task,cap,cert)
    return cert


def at_overlap(task, q):
    # A codebook of a prescribed depth is available on every read.
    return solve(task,(SKIP, Action("read",ZERO,F(q))), ZERO)


def masks(m,k):
    return tuple(sum(1<<i for i in idx) for idx in combinations(range(m),k))


def one_bit(m,d,h):
    """Exact optimum by smallest possible intersection of the omission sets."""
    w = min(h,m-h)
    num = 0
    for i in range(min(w,d)+1):
        for j in range(min(w,d-i)+1):
            num += abs(i-j)*comb(w,i)*comb(w,j)*comb(m-2*w,d-i-j)
    return F(d*h,m) + F(num,2*comb(m,d))


def overlap_bounds(m,d,h,M):
    """Uniform i.i.d. codebook lower bound, tail union upper bound, both exact."""
    D = comb(m,d)
    tail = 0
    lower = upper = ZERO
    for i in range(min(h,d),0,-1):
        tail += comb(h,i)*comb(m-h,d-i)
        lower += 1-F(D-tail,D)**M
        upper += min(ONE,F(M*tail,D))
    return lower, upper


def exact_book(m,d,h,M):
    """Exhaustive small fixed-length codebooks. Repetition cannot help."""
    D,lists = masks(m,d),masks(m,h)
    scores = {s: tuple((s&x).bit_count() for x in D) for s in lists}
    best,policy,total = -1,(),0
    for book in combinations(lists,min(len(lists),M)):
        value = sum(map(max,zip(*(scores[s] for s in book))))
        total += 1
        if value > best:
            best,policy = value,book
    return F(best,len(D)),policy,total
