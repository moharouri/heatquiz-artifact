"""Light-weight analysis of keyboard (symbolic) answers.

Converts the restricted LaTeX produced by the Heat Quiz keyboards into a Python
expression built only from whitelisted pieces (generated identifiers, numbers,
operators, sqrt, pi) and evaluates it at random points to test algebraic
equivalence with an accepted solution. Anything outside the grammar is reported
as undecidable instead of guessed.
"""
import collections
import itertools
import math
import random
import re

import numpy as np

GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta", "iota",
         "kappa", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "upsilon", "phi", "varphi", "chi", "psi",
         "omega", "Gamma", "Delta", "Theta", "Lambda", "Xi", "Phi", "Psi", "Omega", "Sigma", "infty", "ell"}
MODIFIERS = {"dot", "ddot", "overline", "bar", "hat", "tilde", "vec"}
DROP = {"rm", "mathrm", "text", "it", "bf", "left", "right", "displaystyle", "operatorname"}


class Unsupported(Exception):
    pass


def normalise(s):
    """Canonical string form used for counting identical answers."""
    s = (s or "").strip()
    s = re.sub(r"\\(rm|mathrm|text|it|bf)\s*", "", s)
    s = re.sub(r"\\left|\\right", "", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\,", "").replace("\\ ", "")
    s = re.sub(r"\^\{\}", "", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"([\^_])\{([A-Za-z0-9])\}", r"\1\2", s)
    s = re.sub(r"(?<![A-Za-z])\{([A-Za-z0-9])\}", r"\1", s)   # {L} -> L, but keep \dot{Q}
    s = re.sub(r"\^\{?1\}?(?![0-9])", "", s)
    depth = s.count("(") - s.count(")")
    if depth > 0:
        s += ")" * depth          # the legacy keyboard closed open brackets implicitly
    return s


TOKEN = re.compile(r"\\[A-Za-z]+|[A-Za-z]|\d+(?:\.\d+)?|\S")


def tokens(s):
    return TOKEN.findall(normalise(s))


class Parser:
    def __init__(self, s):
        self.t = TOKEN.findall(s)
        self.i = 0
        self.names = {}
        self.used = set()

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def group_raw(self):
        """Raw token text of a {group} or a single token (for subscripts)."""
        tok = self.take()
        if tok == "{":
            depth, out = 1, []
            while True:
                x = self.take()
                if x is None:
                    raise Unsupported("unclosed group")
                if x == "{":
                    depth += 1
                elif x == "}":
                    depth -= 1
                    if depth == 0:
                        break
                out.append(x)
            return "".join(out)
        if tok is None:
            raise Unsupported("missing group")
        return tok

    def group_expr(self):
        if self.peek() == "{":
            self.take()
            e = self.sequence(stop="}")
            if self.take() != "}":
                raise Unsupported("unclosed group")
            return e
        tok = self.peek()
        if tok is None:
            raise Unsupported("missing exponent")
        return self.atom()

    def symbol(self, name):
        sub, exp = "", None
        while self.peek() in ("_", "^"):
            if self.take() == "_":
                sub += self.group_raw().replace("\\", "")
            else:
                exp = self.group_expr()
        full = name + ("_" + sub if sub else "")
        ident = self.names.setdefault(full, f"v{len(self.names)}")
        self.used.add(ident)
        return f"({ident})" + (f"**({exp})" if exp is not None else "")

    def atom(self):
        tok = self.take()
        if tok is None:
            raise Unsupported("unexpected end")
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            out = tok
            if self.peek() == "^":
                self.take()
                out = f"({out})**({self.group_expr()})"
            return out
        if tok == "(":
            e = self.sequence(stop=")")
            if self.peek() == ")":
                self.take()
            out = f"({e})"
            if self.peek() == "^":
                self.take()
                out = f"{out}**({self.group_expr()})"
            return out
        if tok == "{":
            e = self.sequence(stop="}")
            if self.take() != "}":
                raise Unsupported("unclosed brace")
            return f"({e})"
        if tok.startswith("\\"):
            cmd = tok[1:]
            if cmd in DROP:
                return None
            if cmd == "sqrt":
                return f"sqrt({self.group_expr()})"
            if cmd == "frac":
                return f"(({self.group_expr()})/({self.group_expr()}))"
            if cmd == "pi":
                return "(pi)"
            if cmd in MODIFIERS:
                return self.symbol(cmd + ":" + self.group_raw().replace("\\", ""))
            if cmd in GREEK:
                return self.symbol(cmd)
            raise Unsupported(tok)
        if re.fullmatch(r"[A-Za-z]", tok):
            name = tok
            while self.peek() and re.fullmatch(r"[A-Za-z]", self.peek()):
                name += self.take()          # multi-letter names (Re, Nu, Sc) are single quantities
            return self.symbol(name)
        if tok == "'":
            return None
        raise Unsupported(tok)

    def sequence(self, stop=None):
        out, last_operand = [], False
        while self.peek() is not None and self.peek() != stop:
            tok = self.peek()
            if tok in ("+", "-", "*", "/"):
                self.take()
                out.append({"*": "*", "/": "/", "+": "+", "-": "-"}[tok])
                last_operand = False
                continue
            if tok == "=":
                raise Unsupported("nested equation")
            if tok in (")", "}"):
                raise Unsupported("unbalanced")
            a = self.atom()
            if a is None:
                continue
            if last_operand:
                out.append("*")
            out.append(a)
            last_operand = True
        return "".join(out) if out else "0"


def compile_answer(latex, shared_names):
    """Return (kind, python_expression) where kind is 'eq' or 'expr'."""
    s = normalise(latex)
    parts = s.split("=")
    if len(parts) > 2:
        raise Unsupported("chained equation")
    exprs = []
    for part in parts:
        p = Parser(part)
        p.names = shared_names
        e = p.sequence()
        if p.peek() is not None:
            raise Unsupported("trailing tokens")
        exprs.append(e)
    if len(exprs) == 2:
        return "eq", f"({exprs[0]})-({exprs[1]})"
    return "expr", exprs[0]


def _evaluate(expr, values):
    env = {"sqrt": math.sqrt, "pi": math.pi, **values}
    return eval(expr, {"__builtins__": {}}, env)  # expr contains only whitelisted pieces


def equivalent(answer, solution, samples=4):
    """True / False, or None when either side is outside the supported grammar."""
    names = {}
    try:
        ka, ea = compile_answer(answer, names)
        ks, es = compile_answer(solution, names)
    except (Unsupported, RecursionError):
        return None
    if ka != ks:
        return False
    rng = random.Random(7)
    ratio = None
    for _ in range(samples):
        values = {v: rng.uniform(1.3, 3.7) for v in names.values()}
        try:
            fa, fs = _evaluate(ea, values), _evaluate(es, values)
        except (ZeroDivisionError, OverflowError, ValueError, TypeError, SyntaxError):
            return None
        if isinstance(fa, complex) or isinstance(fs, complex):
            return None
        if ka == "expr":
            if abs(fa - fs) > 1e-9 * max(1.0, abs(fs)):
                return False
        else:
            if abs(fs) < 1e-12:
                if abs(fa) > 1e-9:
                    return False
                continue
            r = fa / fs
            if abs(r) < 1e-12:
                return False
            if ratio is None:
                ratio = r
            elif abs(r - ratio) > 1e-7 * max(1.0, abs(ratio)):
                return False
    return True


def constant_value(latex):
    names = {}
    try:
        kind, e = compile_answer(latex, names)
    except (Unsupported, RecursionError):
        return None
    if kind != "expr" or names:
        return None
    try:
        v = _evaluate(e, {})
    except (ZeroDivisionError, OverflowError, ValueError, TypeError, SyntaxError):
        return None
    return v if isinstance(v, (int, float)) else None


def top_terms(s):
    s = normalise(s)
    if "=" in s:
        lhs, rhs = s.split("=", 1)
        s = lhs + "-(" + rhs + ")" if lhs not in ("0", "") else rhs
    terms, depth, cur = [], 0, ""
    for ch in s:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if depth == 0 and ch in "+-" and cur:
            terms.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        terms.append(cur)
    out = collections.Counter()
    for x in terms:
        x = x.lstrip("+")
        out[x.lstrip("-")] += 1
    return out


def _strip(s, mark):
    return re.sub(r"\%s(\{[^{}]*\}|\\[A-Za-z]+|.)" % mark, "", s)


def is_fragment(answer, solution):
    ta, ts = tokens(answer), tokens(solution)
    if not ta:
        return True
    a = normalise(answer)
    if "=" in a:
        lhs, rhs = a.split("=", 1)
        if lhs == rhs or (len(tokens(lhs)) <= 1 and len(tokens(rhs)) <= 1 and len(ts) >= 5):
            return True
    return len(ta) <= 2 and len(ts) >= 5


CATEGORIES = ["Missing term(s)", "Extra term(s)", "Sign error", "Exponent or power", "Index (subscript) confusion",
              "One quantity substituted", "Same symbols, other arrangement", "Decimal approximation", "Other"]


def structural_category(answer, solution):
    a, s = normalise(answer), normalise(solution)
    ta, ts = tokens(answer), tokens(solution)
    va, vs = constant_value(answer), constant_value(solution)
    if va is not None and vs is not None and vs != 0 and abs(va - vs) / abs(vs) < 0.02:
        return "Decimal approximation"
    if a.replace("-", "+").lstrip("+") == s.replace("-", "+").lstrip("+") or a == "-(" + s + ")" or s == "-(" + a + ")":
        return "Sign error"
    if sorted(ta) == sorted(ts):
        return "Same symbols, other arrangement"
    A, S = top_terms(answer), top_terms(solution)
    if len(S) > 1 and A != S and not (A - S) and (S - A):
        return "Missing term(s)"
    if len(A) > 1 and A != S and not (S - A) and (A - S):
        return "Extra term(s)"
    if _strip(a, "^") == _strip(s, "^"):
        return "Exponent or power"
    if _strip(a, "_") == _strip(s, "_"):
        return "Index (subscript) confusion"
    if len(ta) == len(ts) and sum(x != y for x, y in zip(ta, ts)) == 1:
        return "One quantity substituted"
    if len(S) > 1 and len(A) >= 1 and sum((A & S).values()) >= 1 and len(A) < len(S):
        return "Missing term(s)"
    return "Other"


def split_terms(s):
    """Top-level additive terms of a normalised expression as (sign, text)."""
    out, depth, cur, sign = [], 0, "", 1
    for ch in s:
        if ch in "({":
            depth += 1
        elif ch in ")}":
            depth -= 1
        if depth == 0 and ch in "+-":
            if cur:
                out.append((sign, cur))
            elif ch == "-":
                sign = -sign
                continue
            sign, cur = (1 if ch == "+" else -1), ""
            continue
        cur += ch
    if cur:
        out.append((sign, cur))
    return out


def _terms(latex, names):
    s = normalise(latex)
    sides = s.split("=")
    if len(sides) > 2:
        raise Unsupported("chained equation")
    terms, used = [], set()
    for side_idx, side in enumerate(sides):
        for sign, txt in split_terms(side):
            p = Parser(txt)
            p.names = names
            e = p.sequence()
            if p.peek() is not None:
                raise Unsupported("trailing tokens")
            used |= p.used
            terms.append((sign if side_idx == 0 else -sign, e))
    return ("eq" if len(sides) == 2 else "expr"), terms, used


def _matrix(terms, points):
    m = np.empty((len(terms), len(points)))
    for i, (sign, e) in enumerate(terms):
        for j, values in enumerate(points):
            v = _evaluate(e, values)
            if isinstance(v, complex):
                raise ValueError("complex")
            m[i, j] = sign * v
    return m


def _same(v, a, scaled):
    if scaled:
        aa = float(a @ a)
        if aa < 1e-24:
            return float(v @ v) < 1e-18
        lam = float(v @ a) / aa
        return abs(lam) > 1e-9 and np.linalg.norm(v - lam * a) <= 1e-7 * max(np.linalg.norm(v), 1e-12)
    return np.linalg.norm(v - a) <= 1e-8 * max(1.0, np.linalg.norm(a))


SIMPLE = [0.0, 1.0, 0.5, 1 / 3, 0.25, 2.0, 3.0, 2 / 3, 0.75, 1 / 6]


def algebraic_category(answer, solution, n_points=5):
    """Domain-aware category of a rejected answer relative to one accepted solution, or None.

    Every test is a substitution followed by an equivalence check at random points, so a
    category is only assigned when the rejected answer *equals* the modified solution.
    """
    names = {}
    try:
        ka, ta, ua = _terms(answer, names)
        ks, ts, us = _terms(solution, names)
    except (Unsupported, RecursionError):
        return None
    if not ta or not ts or len(ts) > 8 or len(ta) > 8:
        return None
    rng = random.Random(11)
    points = [{v: rng.uniform(1.3, 3.7) for v in names.values()} for _ in range(n_points)]
    inv = {v: k for k, v in names.items()}
    scaled = ka == "eq" or ks == "eq"

    def total(terms, overrides=None):
        pts = points
        if overrides:
            pts = []
            for p in points:
                q = dict(p)
                for ident, rule in overrides.items():
                    q[ident] = rule(p) if callable(rule) else rule
                pts.append(q)
        try:
            return _matrix(terms, pts)
        except (ZeroDivisionError, OverflowError, ValueError, TypeError, SyntaxError):
            return None

    A, S = total(ta), total(ts)
    if A is None or S is None:
        return None
    a, s = A.sum(0), S.sum(0)
    if _same(a, s, scaled):
        return "Equivalent to an accepted answer"
    if not names:                                    # pure numbers (view factors, ratios)
        av, sv = a[0], s[0]
        if abs(av - (1 - sv)) < 1e-6 * max(1, abs(sv)):
            return "Complement error (1 - F)"
        if sv and abs(av - sv) / abs(sv) < 0.02:
            return "Decimal approximation"
        if any(abs(av - x) < 1e-9 for x in SIMPLE):
            return "Simple-fraction guess"
        return "Other numeric value"

    def matches(terms, overrides, target):
        m = total(terms, overrides)
        return m is not None and _same(m.sum(0), target, scaled)

    # reflectance and transmittance interchanged (only where both quantities exist)
    swap = {}
    for ident in us | ua:
        full = inv[ident]
        for x, y in (("rho", "tau"), ("tau", "rho")):
            if full.startswith(x) and (y + full[len(x):]) in names:
                other = names[y + full[len(x):]]
                swap[ident] = (lambda o: (lambda p: p[o]))(other)
    if swap and matches(ts, swap, a):
        return "Reflectance and transmittance confused"
    # black-body assumption: emissivity / absorptivity set to one
    bb = {i: 1.0 for i in us if inv[i].startswith(("epsilon", "alpha", "varepsilon"))}
    if bb and matches(ts, bb, a):
        return "Black-body assumption (emissivity omitted)"
    # view factors omitted (set to 1), dropped (0) or added, on either side
    for side_terms, side_ids, target in ((ts, us, a), (ta, ua, s)):
        phis = sorted(i for i in side_ids if inv[i].startswith("Phi"))[:4]
        for combo in itertools.product((None, 0.0, 1.0), repeat=len(phis)):
            ov = {i: v for i, v in zip(phis, combo) if v is not None}
            if ov and matches(side_terms, ov, target):
                return "View factor error"
    # sign errors and dropped top-level terms
    k = len(ts)
    if k <= 7:
        combos = np.array(list(itertools.product((-1, 0, 1), repeat=k)))
        combos = combos[np.any(combos != 0, axis=1)]
        for c, v in zip(combos, combos @ S):
            if _same(a, v, scaled):
                return "Sign error" if np.all(c != 0) else "Missing term(s)"
    if not scaled and _same(a, -s, False):
        return "Sign error"
    # dropped factors or terms inside products: zero one or two quantities of the solution
    cand = sorted(i for i in us if not inv[i].startswith("Phi"))
    for r in (1, 2):
        for group in itertools.combinations(cand, r):
            if matches(ts, {i: 0.0 for i in group}, a):
                return "Missing term(s)"
    # additional terms: zero quantities that only the answer contains
    cand = sorted(ua - us)
    for r in (1, 2):
        for group in itertools.combinations(cand, r):
            if matches(ta, {i: 0.0 for i in group}, s):
                return "Extra term(s)"
    if len(ta) > 1:
        c2 = np.array(list(itertools.product((0, 1), repeat=len(ta))))
        c2 = c2[(c2.sum(1) > 0) & (c2.sum(1) < len(ta))]
        for v in c2 @ A:
            if _same(v, s, scaled):
                return "Extra term(s)"
    return None


def closest(answer, solutions):
    ta = collections.Counter(tokens(answer))

    def score(sol):
        ts = collections.Counter(tokens(sol))
        inter = sum((ta & ts).values())
        union = sum((ta | ts).values()) or 1
        return inter / union

    return max(solutions, key=score)


if __name__ == "__main__":
    sol = r"\sigma \cdot A_1 \cdot ( \epsilon_1 \cdot T^4_1 + \rho_1 \cdot T^4_A )"
    tests = [
        (r"\sigma \cdot A_1 \cdot ( \epsilon_1 \cdot T^4_1 + \rho_1 \cdot T^4_A", True),
        (r"\sigma \cdot \epsilon_1 \cdot A_1 \cdot T^4_1 + \sigma \cdot A_1 \cdot \rho_1 \cdot T^4_A", True),
        (r"\sigma \cdot T^4_1 \cdot A_1 \cdot \epsilon_1", False),
    ]
    for ans, want in tests:
        print(equivalent(ans, sol), want, structural_category(ans, sol))
    print(equivalent(r"0 = \dot{Q}_{2} - \dot{Q}_{1}", r"0 = - \dot{Q}_{1} + \dot{Q}_{2}"))
    print(equivalent(r"1 - 2/\pi", r"( \pi - 2 ) / \pi"), equivalent(r"1/3", r"1 - 1 / \sqrt{2}"))
    print(structural_category(r"\alpha \cdot L^1 / \lambda", r"\alpha \cdot L^1 / \lambda_{solid}"))
    print(structural_category(r"W^{1} \cdot m^{-2} \cdot K^{-1}", r"W^{1} \cdot m^{-1} \cdot K^{-1}"))
    print(structural_category(r"2 / \pi", r"1 - 2 / \pi"), structural_category("0.29", r"1 - 1/\sqrt{2}"))
    print(is_fragment("3", sol), is_fragment(r"\sigma = \sigma", sol), is_fragment("1/3", "1 - 1/\\sqrt{2}"))
