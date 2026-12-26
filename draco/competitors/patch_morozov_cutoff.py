"""Permit a local move when Morozov's optimizer has no finite cutoff."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_bytes()
for old, new in (
    (b"  if (o.inf > std::numeric_limits<Cost>::max())\n    return {};\n  const auto downcast_inf = (Cost)o.inf;\n",
     b"  const bool has_cutoff = o.inf <= std::numeric_limits<Cost>::max();\n"
     b"  const auto downcast_inf = has_cutoff ? (Cost)o.inf : std::numeric_limits<Cost>::max();\n"),
    (b"  used[u] = rev;\n  for (size_t i = 0; i < mut.node_muts.size(); ++i) {\n",
     b"  used[u] = rev;\n  // Without a cutoff, skip propagation and test the single move normally.\n"
     b"  for (size_t i = 0; has_cutoff && i < mut.node_muts.size(); ++i) {\n"),
):
    if b"\r\n" in source:
        old, new = old.replace(b"\n", b"\r\n"), new.replace(b"\n", b"\r\n")
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r} in {path}")
    source = source.replace(old, new)
path.write_bytes(source)
