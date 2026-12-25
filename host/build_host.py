"""Builds one shared library per kernel variant for x86-64."""
import subprocess, glob, os, sys, concurrent.futures as cf
import os.path; R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")); T=f"{R}/src/esp-tflm"; U=f"{R}/src/tflm"; E=f"{R}/src/esp-nn-1.6.0"; C=f"{R}/src/cmsis-nn"
TM="tensorflow/lite/micro"
micro=[f"{TM}/{f}.cc" for f in "debug_log flatbuffer_conversions flatbuffer_utils memory_helpers micro_allocation_info micro_allocator micro_context micro_interpreter_context micro_interpreter_graph micro_interpreter micro_log micro_op_resolver micro_profiler micro_resource_variable micro_utils system_setup micro_time micro_common".split()]
micro+=[f"{TM}/memory_planner/greedy_memory_planner.cc",f"{TM}/memory_planner/linear_memory_planner.cc"]+[f"{TM}/arena_allocator/{f}.cc" for f in "non_persistent_arena_buffer_allocator persistent_arena_buffer_allocator single_arena_buffer_allocator".split()]
micro+=[f"{TM}/kernels/internal/{f}.cc" for f in "common portable_tensor_utils quantization_util tensor_ctypes".split()]
common=[f"{TM}/kernels/{f}.cc" for f in "conv_common depthwise_conv_common fully_connected_common pooling_common softmax_common add_common reshape reshape_common kernel_util".split()]
ops="conv depthwise_conv fully_connected pooling softmax add".split()
# kernel_util, activations helpers etc. are pulled in as needed
def variant(name):
    d=dict(name=name,flags=[],kern=[],extra=[],inc=[],root=T)
    if name in("ref_u","ref_t"):
        d["kern"]=[f"{TM}/kernels/{o}.cc" for o in ops]; d["flags"]+=["-DNK_RULE="+("1" if name=="ref_u" else "2")]; d["swap"]=True
    elif name in("ref_d","ref_s"):
        d["kern"]=[f"{TM}/kernels/{o}.cc" for o in ops]
        if name=="ref_s": d["flags"]+=["-DTFLITE_SINGLE_ROUNDING=1"]
    elif name.startswith("espnn"):
        d["kern"]=[f"{TM}/kernels/esp_nn/{o}.cc" for o in ops]; d["flags"]+=["-DESP_NN"]
        opt=name!="espnn_ansi"
        d["flags"]+=["-DCONFIG_NN_OPTIMIZED=1","-DCONFIG_NN_OPTIMIZATIONS=1"] if opt else ["-DCONFIG_NN_ANSI_C=1","-DCONFIG_NN_OPTIMIZATIONS=0"]
        if name=="espnn_skip": d["flags"]+=["-DSKIP_NUDGE"]
        src=open(f"{E}/CMakeLists.txt").read().split("set(c_srcs")[1].split(")")[0].replace('"','').split()
        d["extra"]=[f"{E}/{s}" for s in src]; d["inc"]=[f"{R}/shim",f"{E}/include",f"{E}/src/common"]
    elif name.startswith("cmsis"):
        d["kern"]=[f"{U}/{TM}/kernels/cmsis_nn/{o}.cc" for o in ops]; d["flags"]+=["-DCMSIS_NN","-D__GNUC_PYTHON__"]
        if name=="cmsis_s": d["flags"]+=["-DCMSIS_NN_USE_SINGLE_ROUNDING","-DTFLITE_SINGLE_ROUNDING=1"]
        d["extra"]=sorted(glob.glob(f"{C}/Source/**/*.c",recursive=True)); d["inc"]=[C,f"{C}/Include"]
    return d
def build(name,more=False):
    """more: limits and extra operators for the larger networks of h12; the library is then called libnk_NAME_x.so."""
    v=variant(name); b=f"{R}/build/{name}"+("_x" if more else ""); os.makedirs(b,exist_ok=True); os.chdir(T)
    inc=["-I.","-Ithird_party/flatbuffers/include","-Ithird_party/gemmlowp","-Ithird_party/ruy",f"-I{R}/core"]+[f"-I{i}" for i in v["inc"]]
    base=["-O2","-fPIC","-fvisibility=hidden","-DTF_LITE_STATIC_MEMORY","-DTF_LITE_DISABLE_X86_NEON","-DFLATBUFFERS_LOCALE_INDEPENDENT=0","-w"]+(["-DNK_MAX_OPS=96","-DNK_MORE_OPS","-DNK_ARENA=(12<<20)"] if more else [])+v["flags"]+inc
    mc=[f"{R}/core/rules_common.cc" if v.get("swap") and f.endswith("kernels/internal/common.cc") else f for f in micro]
    srcs=mc+common+([f"{TM}/kernels/{f}.cc" for f in "pad pad_common reduce reduce_common transpose transpose_common".split() if os.path.exists(f"{T}/{TM}/kernels/{f}.cc")] if more else [])+v["kern"]+[f"{R}/core/nk_core.cc",f"{R}/core/nk_host.cc"]+v["extra"]
    objs=[]; jobs=[]
    with cf.ThreadPoolExecutor(2) as ex:
        for s in srcs:
            o=f"{b}/{s.replace('/','_')}.o"; objs.append(o)
            cc=["gcc","-std=gnu11"] if s.endswith(".c") else ["g++","-std=gnu++17","-fno-exceptions","-fno-rtti"]
            jobs.append((s,ex.submit(subprocess.run,cc+base+["-c",s,"-o",o],capture_output=True,text=True)))
        bad=[(s,j.result().stderr) for s,j in jobs if j.result().returncode]
    if bad: print(name,"FAILED",len(bad)); [print(s,e[:900]) for s,e in bad[:3]]; return False
    r=subprocess.run(["g++","-shared","-Wl,-Bsymbolic","-Wl,--no-undefined","-Wl,--gc-sections","-o",f"{R}/build/libnk_{name}{'_x' if more else ''}.so"]+objs+["-lm"],capture_output=True,text=True)
    if r.returncode: print(name,"LINK",r.stderr[:3000]); return False
    print(name,"ok"); return True
if __name__=="__main__":
    more="--more" in sys.argv
    for n in [a for a in sys.argv[1:] if a!="--more"] or ["ref_d","ref_s","espnn_ansi","espnn_opt","espnn_skip","cmsis_d","cmsis_s"]: build(n,more)
