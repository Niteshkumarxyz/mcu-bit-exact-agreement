"""Turns the text packed by NK.pack() in the browser back into the raw board log.

usage: python3 unpack.py TAG FILE [FILE ...]
FILE are the saved outputs of NK.pack() and NK.part(k), in order.  The first eight bytes of the
SHA-256 of the unpacked text must equal the value that NK.pack() returned.  Raw lines are rebuilt with their CRC32, as the boards sent them.
"""
import gzip, hashlib, json, os, re, sys, zlib, base64
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "logs")

SHA = []
def rows(path):
    j = json.load(open(path)); out = []
    for part in j:
        t = re.sub(r"^\[javascript_tool:javascript_exec\] ", "", part.get("text", ""))
        if t.startswith("[") and '"' in t: out += json.loads(t)
        elif t.startswith("{") and '"sha"' in t: SHA.append(json.loads(t)["sha"].replace(" ", ""))
    return out

def main():
    tag, files = sys.argv[1], sys.argv[2:]
    r = [x for f in files for x in rows(f) if not x.startswith("....")]
    b = "".join(r).replace(" ", ""); b += "=" * (-len(b) % 4)
    text = gzip.decompress(base64.b64decode(b.replace("-", "+").replace("_", "/")))
    got = hashlib.sha256(text).hexdigest()[:16]
    assert [got] == SHA, (got, SHA)
    e = np.load(os.path.join(HERE, "..", "data", "expect.npz"))
    names = ["ic", "kws", "vww", "ad"]
    raw, n = [], 0
    for l in text.decode().split("\n"):
        if l.startswith("@"): raw.append(l); continue
        if l.startswith("!"): raw.append(l[1:]); n += 1; continue
        if l.startswith("a "):
            _, m, i, us, od, c = l.split(" ")
            d = e[f"{names[int(m)]}_{c.lower()}"][int(i)]
            l = f"A {m} {i} {us} {od} " + " ".join(f"{int(x):08x}" for x in d)
        raw.append(l + f"~{zlib.crc32(l.encode()):08x}")
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(os.path.join(OUT, tag + ".log.gz"), "wt", compresslevel=9) as f: f.write("\n".join(raw) + "\n")
    print(tag, "lines", len(raw), "bad CRC", n, "runs", sum(x.startswith("@RUN") for x in raw))

if __name__ == "__main__": main()
