import io, sys, runpy
p = sys.argv[1]; pairs = runpy.run_path(sys.argv[2])["PAIRS"]
s = io.open(p, encoding="utf-8").read()
for old, new in pairs:
    c = s.count(old)
    if c != 1:
        raise SystemExit(f"count {c} for: {old[:100]!r}")
    s = s.replace(old, new)
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok", len(pairs))
