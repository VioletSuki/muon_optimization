"""Check the polynomial bounds and the two-by-two example in exact arithmetic.

Run with python check_proof.py. All decimal constants are rational. The checks
use sign brackets and interval bounds, without sampling a grid or rounding a
square root. Only the Python standard library is required.
"""

from fractions import Fraction as Q


A, B, C = map(Q, ("3.4445", "4.7750", "2.0315"))


def p(x):
    return x * (A + x**2 * (-B + C * x**2))


def derivative(x):
    return A - 3 * B * x**2 + 5 * C * x**4


def check_polynomial():
    # The derivative is quadratic in x^2. Two separated changes of sign
    # account for all of its nonnegative zeros.
    brackets = [
        ("0.55452", "0.55453", "1.202", "1.203", 1),
        ("1.05013", "1.05014", "0.681", "0.682", -1),
    ]
    floor, cap = Q("0.68"), Q("1.21")
    for u, v, low, high, sign in brackets:
        u, v = Q(u), Q(v)
        assert 0 < u < v < cap
        assert sign * derivative(u) > 0 > sign * derivative(v)
        lower = A * u + C * u**5 - B * v**3
        upper = A * v + C * v**5 - B * u**3
        assert floor < Q(low) < lower < upper < Q(high) < cap
    assert p(0) == 0
    assert Q("0.977") < p(cap) < Q("0.978")
    assert floor < p(floor) < cap
    # p(x)/x >= A - B*floor^2 > 1 on (0, floor].
    assert A - B * floor**2 > 1
    print("Polynomial bounds verified on [0, 1.21].")


def check_example():
    # (x, y) are the diagonal entries of the actual iterate. The last
    # interval bounds the scale factor for matching the norm of I_2.
    boxes = {
        4: ("1.133", "1.134", "0.684", "0.685", "1.067", "1.069"),
        5: ("0.752", "0.753", "1.131", "1.132", "1.040", "1.042"),
    }
    x, y = Q(35, 37), Q(12, 37)
    assert x**2 + y**2 == 1
    assert Q(35**2 + 12**2, 2) > 640
    for q in range(1, 6):
        x, y = p(x), p(y)
        if q not in boxes:
            continue
        xl, xu, yl, yu, sl, su = map(Q, boxes[q])
        assert 0 < xl < x < xu and 0 < yl < y < yu
        assert 0 < sl < su
        assert sl**2 * (xu**2 + yu**2) < 2 < su**2 * (xl**2 + yl**2)
        for mode, lo, hi in (("raw", 1, 1), ("matched", sl, su)):
            a, b = lo * xl, hi * xu
            c, d = lo * yl, hi * yu
            assert 0 < a < b < 35 and 0 < c < d < 12
            if q == 4:
                assert d < 1 < a
                assert (a - 1)**2 + (1 - d)**2 > Q("0.33")**2
                assert (35 - a)**2 + (12 - c)**2 < 2 * 638
            else:
                assert b < 1 < c
                assert (1 - a)**2 + (d - 1)**2 < Q("0.29")**2
                assert (35 - b)**2 + (12 - d)**2 > 2 * 643
                assert (35 - a)**2 + (12 - c)**2 < 2 * 646
                # The alignment inequality applies at the next iterate
                # in both modes, since its rescaling is at least 1/1.21.
                cap = Q("1.21")
                assert 2 * 643 > 35**2
                assert 646 - Q("0.68") * 35 / cap + cap**2 < 638
            print(f"q={q}, {mode}: distance and objective bounds verified.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    check_polynomial()
    check_example()
