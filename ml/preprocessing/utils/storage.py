"""Logical byte accounting and conservative allocation estimates for NTFS."""
import ctypes
import os
from pathlib import Path

def cluster_bytes(path):
    if os.name!="nt": return os.statvfs(path).f_frsize
    sectors=ctypes.c_ulong()
    per_sector=ctypes.c_ulong()
    free=ctypes.c_ulong()
    total=ctypes.c_ulong()
    ok=ctypes.windll.kernel32.GetDiskFreeSpaceW(str(Path(path).resolve().anchor),ctypes.byref(sectors),
             ctypes.byref(per_sector),ctypes.byref(free),ctypes.byref(total))
    return sectors.value*per_sector.value if ok else 65536

def allocation(size,cluster):
    return ((size+cluster-1)//cluster)*cluster

def footprint(path):
    cluster=cluster_bytes(path)
    logical=allocated=files=0
    for folder,_,names in os.walk(path):
        for name in names:
            try: size=os.stat(os.path.join(folder,name)).st_size
            except FileNotFoundError: continue
            logical+=size
            allocated+=allocation(size,cluster)
            files+=1
    return dict(logical_bytes=logical,allocation_upper_bytes=allocated,files=files,cluster_bytes=cluster)

