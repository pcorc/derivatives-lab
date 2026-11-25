import io, sys, json
p = sys.argv[1]; pairs = json.load(io.open(sys.argv[2], encoding="utf-8"))
s = io.open(p, encoding="utf-8").read()
for old, new in pairs:
    c = s.count(old)
    if c != 1:
        raise SystemExit(f"count {c} for: {old[:80]}")
    s = s.replace(old, new)
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok", len(pairs))
