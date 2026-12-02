#!/usr/bin/env python3
"""Show that H13 scalar maximum/minimum and leaky_relu share the silu task words.

Prints, per row, how many 32-bit task words differ from silu at the same CHW.
"""
import re
from pathlib import Path

H13 = Path(__file__).resolve().parents[2] / "plugins/H13"
text = (H13 / "H13ElementwiseTemplates.inc").read_text()
words = {match.group(1): [int(word, 16) for word in re.findall(r"0x[0-9a-f]+", match.group(2))]
         for match in re.finditer(r"kElementwiseTask(\d+)\[\] = \{(.*?)\};", text, re.DOTALL)}
rows = re.findall(r"\{ElementwiseKind::(\w+), static_cast<std::uint8_t>\(\w+::(\w+)\), "
                  r"\{(\d+), 1, 1\}, kElementwiseTask(\d+)", text)
silu = {chw: words[task] for kind, op, chw, task in rows if kind == "Unary" and op == "Silu"}
for kind, op, chw, task in rows:
    if chw in silu and (kind == "BinaryScalar" or op == "LeakyRelu"):
        differ = sum(a != b for a, b in zip(words[task], silu[chw]))
        differ += abs(len(words[task]) - len(silu[chw]))
        print(f"{kind} {op} ({chw},1,1): {differ} task words differ from silu")
