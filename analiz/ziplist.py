"""Read only the central directory of a remote zip via HTTP range requests and list file names."""
import struct, sys, urllib.request
url, size = sys.argv[1], int(sys.argv[2])

def rng(a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req, timeout=120).read()

tail = rng(size - 70000, size - 1)
i = tail.rfind(b"PK\x06\x06")          # zip64 end of central directory record
if i >= 0:
    cd_size, cd_off = struct.unpack("<QQ", tail[i + 40:i + 56])
else:
    j = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[j + 12:j + 20])
cd = rng(cd_off, cd_off + cd_size - 1)
names, p = [], 0
while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
    n, m, k = struct.unpack("<HHH", cd[p + 28:p + 34])
    names.append(cd[p + 46:p + 46 + n].decode("utf-8", "replace"))
    p += 46 + n + m + k
open("gcnt_files.txt", "w").write("\n".join(names))
print("files:", len(names))
