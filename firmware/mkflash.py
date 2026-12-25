"""Joins bootloader, partition table, application and benchmark data into one 4 MB image (for emulation)."""
import sys
name,target,out=sys.argv[1:4]; R=__import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"..")); o=f"{R}/build/fw2_{name}/out"
img=bytearray(b"\xff"*(4<<20))
def put(a,f):
    d=open(f,"rb").read(); img[a:a+len(d)]=d; return len(d)
put(0x1000 if target=="esp32" else 0,f"{o}/bootloader/bootloader.bin"); put(0x8000,f"{o}/partition_table/partition-table.bin")
n=put(0x10000,f"{o}/mcu_cluster_node.bin"); assert n<=0x110000,n
put(0x120000,f"{R}/fw/bench.bin"); open(out,"wb").write(img); print("app bytes",n)
