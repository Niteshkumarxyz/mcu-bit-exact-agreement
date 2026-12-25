"""CMSIS-NN and reference kernels for Cortex-M, run under QEMU with files read through semihosting."""
import subprocess, os, sys, glob, concurrent.futures as cf, numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","host")); import build_host as b
R=b.R; CPU={"m4":("cortex-m4","-mfpu=fpv4-sp-d16 -mfloat-abi=hard","mps2-an386",(0,"4M",0x20000000,"4M")),"m7":("cortex-m7","-mfpu=fpv5-sp-d16 -mfloat-abi=hard","mps2-an500",(0,"4M",0x20000000,"4M")),"m55":("cortex-m55","-mfloat-abi=hard","mps3-an547",(0,"512K",0x60000000,"16M")),"m3":("cortex-m3","-mfloat-abi=soft","mps2-an385",(0,"4M",0x20000000,"4M"))}
def go(cpu,var):
    c,fp,mach,(co,cl,ro,rl)=CPU[cpu]; v=b.variant(var); d=f"{R}/build/arm_{cpu}_{var}"; os.makedirs(d,exist_ok=True); os.chdir(b.T)
    inc=["-I.","-Ithird_party/flatbuffers/include","-Ithird_party/gemmlowp","-Ithird_party/ruy",f"-I{R}/core"]+[f"-I{i}" for i in v["inc"]]
    base=f"-mcpu={c} -mthumb {fp} -O2 -ffunction-sections -fdata-sections -DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON -DFLATBUFFERS_LOCALE_INDEPENDENT=0 -DTF_LITE_MCU_DEBUG_LOG -w".split()+(["-DOWN_START"] if cpu=="m55" else [])+[f for f in v["flags"] if f!="-D__GNUC_PYTHON__"]+inc
    srcs=[s for s in b.micro if not s.endswith("debug_log.cc")]+b.common+v["kern"]+[f"{R}/core/nk_core.cc",f"{R}/arm/main.cc",f"{R}/arm/start.c",f"{R}/arm/dbg.cc"]+v["extra"]; objs=[]; jobs=[]
    with cf.ThreadPoolExecutor(2) as ex:
        for s in srcs:
            o=f"{d}/{s.replace('/','_')}.o"; objs.append(o); cc=["arm-none-eabi-gcc","-std=gnu11"] if s.endswith(".c") else ["arm-none-eabi-g++","-std=gnu++17","-fno-exceptions","-fno-rtti","-fno-threadsafe-statics"]
            jobs.append((s,ex.submit(subprocess.run,cc+base+["-c",s,"-o",o],capture_output=True,text=True)))
        bad=[(s,j.result().stderr) for s,j in jobs if j.result().returncode]
    if bad: print(cpu,var,"FAILED",len(bad)); [print(s,e[:700]) for s,e in bad[:3]]; return
    elf=f"{d}/a.elf"; r=subprocess.run(["arm-none-eabi-g++",f"-mcpu={c}","-mthumb"]+fp.split()+["--specs=rdimon.specs","-Wl,--gc-sections","-T",f"{R}/arm/mps.ld",f"-Wl,--defsym=CODE_ORG={co}",f"-Wl,--defsym=CODE_LEN={cl}",f"-Wl,--defsym=RAM_ORG={ro}",f"-Wl,--defsym=RAM_LEN={rl}","-o",elf]+objs+["-lm"],capture_output=True,text=True)
    if r.returncode: print(cpu,var,"LINK",r.stderr[-1500:]); return
    os.chdir(R); q=subprocess.run(["qemu-system-arm","-M",mach,"-nographic","-monitor","none","-serial","none","-semihosting-config","enable=on,target=native","-kernel",elf],capture_output=True,text=True,timeout=1500)
    open(f"{R}/arm/out_{cpu}_{var}.txt","w").write(q.stdout); E=np.load(f"{R}/data/expect.npz"); ok={}
    for l in q.stdout.splitlines():
        if l.startswith("A "):
            p=l.split(); m=["ic","kws","vww","ad"][int(p[1])]; g=np.array([int(x,16) for x in p[3:]],np.uint32); t=ok.setdefault(m,[0,0,0]); t[2]+=1; t[0]+=int((g==E[m+"_d"][int(p[2])]).all()); t[1]+=int((g==E[m+"_s"][int(p[2])]).all())
    print(cpu,var,"traces equal to rule D / rule S / inputs:",ok,"DONE" in q.stdout,q.stderr[-200:],flush=True)
if __name__=="__main__":
    for a in sys.argv[1:]: go(*a.split(":"))
