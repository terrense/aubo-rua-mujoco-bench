"""Per-world storage for unchanged servo targets and synchronous tensor reads."""
import numpy as np


class TargetCache:
    """Only PhysX position and velocity targets persist. Efforts never enter this cache."""
    def __init__(self):
        self.previous={}
        self.writes=self.reused=0

    def update(self,index,values):
        bits=values.tobytes()
        if self.previous.get(index)==bits:
            self.reused+=1
            return False
        self.previous[index]=bits
        self.writes+=1
        return True


class Readback:
    """Reuse tensor descriptors, never physics samples. One blocking D2H copy every tick."""
    def __init__(self):
        self.sources=None

    def __call__(self,tensors):
        import torch
        if self.sources is None:
            if not all(t.is_cuda and t.is_contiguous() for t in tensors):
                raise ValueError("noncontiguous or host physics view")
            self.sources=tuple(tensors)
            self.views=[t.view(torch.uint8).reshape(-1) for t in tensors]
            self.joined=torch.empty(sum(t.numel() for t in self.views),device=tensors[0].device,dtype=torch.uint8)
            self.cpu=torch.empty_like(self.joined,device="cpu",pin_memory=True)
            raw=self.cpu.numpy()
            self.arrays=[]
            offset=0
            for t,chunk in zip(tensors,self.views,strict=True):
                self.arrays.append(np.frombuffer(raw,dtype=str(t.dtype)[6:],count=t.numel(),offset=offset).reshape(t.shape))
                offset+=chunk.numel()
        elif any(s is not t for s,t in zip(self.sources,tensors,strict=True)):
            raise RuntimeError("physics tensor storage changed")
        torch.cat(self.views,out=self.joined)
        self.cpu.copy_(self.joined,non_blocking=False)
        return iter(self.arrays)


def verify_targets(groups,command):
    """Expensive validation in a separate probe. Never on the clock."""
    for g in groups:
        pair=command[:,g.rows,g.col].copy()
        pair[0]-=g.base
        observed=np.stack([g.view.get_dof_position_targets().cpu().numpy(),
                           g.view.get_dof_velocity_targets().cpu().numpy()])
        if not np.array_equal(observed,pair.astype(np.float32)):
            raise RuntimeError("PhysX drive target persistence mismatch")


def linux_performance_mask(root):
    """Use hybrid PMU topology if Linux advertises both core classes."""
    def parse(p):
        result=set()
        for group in p.read_text().strip().split(","):
            first,_,last=group.partition("-")
            result.update(range(int(first),int(last or first)+1))
        return result
    try:
        fast=parse(root/"cpu_core"/"cpus")
        slow=parse(root/"cpu_atom"/"cpus")
    except FileNotFoundError:
        return None
    if not fast or not slow or fast & slow:
        raise RuntimeError("ambiguous CPU classes")
    return fast


def performance_cores():
    """Select faster cores only when the OS exposes distinct CPU classes."""
    import sys
    if sys.platform=="linux":
        import os
        from pathlib import Path
        fast=linux_performance_mask(Path("/sys/bus/event_source/devices"))
        if not fast:return None
        old=os.sched_getaffinity(0)
        chosen=old & fast
        if not chosen:raise RuntimeError("no performance core available")
        os.sched_setaffinity(0,chosen)
        if os.sched_getaffinity(0)!=chosen:
            raise RuntimeError("CPU affinity did not take effect")
        return {"inherited":sum(1<<i for i in old),"selected":sum(1<<i for i in chosen)}
    if sys.platform!="win32":
        return None
    import ctypes as c
    api=c.WinDLL("kernel32",use_last_error=True)
    size=c.c_ulong()
    current=c.c_void_p(-1)
    if not hasattr(api,"GetSystemCpuSetInformation"):
        return None
    query=api.GetSystemCpuSetInformation
    query(None,0,c.byref(size),current,0)
    if not size.value:return None
    buf=c.create_string_buffer(size.value)
    if not query(buf,size,c.byref(size),current,0):
        raise c.WinError(c.get_last_error())
    records={}
    data=buf.raw
    i=0
    while i<size.value:
        length=int.from_bytes(data[i:i+4],"little")
        if length<8 or i+length>size.value:raise ValueError("invalid CPU topology")
        if length>=20 and data[i+4:i+8]==bytes(4) and data[i+12:i+14]==bytes(2):
            records[data[i+14]]=data[i+18]
        i+=length
    if len(set(records.values()))<2:return None
    mask=sum(1<<k for k,v in records.items() if v==max(records.values()))
    old=c.c_size_t()
    machine=c.c_size_t()
    if not api.GetProcessAffinityMask(current,c.byref(old),c.byref(machine)):
        raise c.WinError(c.get_last_error())
    mask&=old.value
    if not mask:return None
    if not api.SetProcessAffinityMask(current,c.c_size_t(mask)):
        raise c.WinError(c.get_last_error())
    actual=c.c_size_t()
    if not api.GetProcessAffinityMask(current,c.byref(actual),c.byref(machine)) or actual.value!=mask:
        raise RuntimeError("CPU affinity did not take effect")
    return {"inherited":old.value,"selected":actual.value}
