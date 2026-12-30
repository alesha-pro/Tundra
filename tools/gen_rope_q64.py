#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Print the two step tables for rope_q64.hpp. No platform libm involved."""
from decimal import Decimal, localcontext


def steps(base, pairs, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        pi = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117")
        scale = Decimal(2)**64 / (2 * pi)
        values = [scale * Decimal(base)**(-Decimal(i) / pairs) for i in range(pairs)]
        assert all(abs(x - round(x)) < Decimal("0.499999999999") for x in values)
        return [round(x) for x in values]


for name, base, n in [("qwen4", 10000000, 32), ("glimmer", 500000, 64)]:
    table = steps(base, n, 90)
    assert table == steps(base, n, 60)
    print(f"STRATA_Q64_TABLE uint64_t {name}[{n}] = {{")
    for start in range(0, n, 4):
        print("    " + ", ".join(f"0x{x:016x}ULL" for x in table[start:start + 4]) + ",")
    print("};")
