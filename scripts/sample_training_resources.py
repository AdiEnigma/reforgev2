"""Sample GPU utilization during a bounded local training run."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import psutil

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seconds",type=int,default=3600)
    args=parser.parse_args()
    folder=Path("benchmarks/results/phase2")
    start=time.monotonic()
    with (folder/"gpu_samples.jsonl").open("a",encoding="utf8") as stream:
        while time.monotonic()-start<args.seconds and not (folder/"test_metrics.json").exists():
            line=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,power.draw","--format=csv,noheader,nounits"],text=True)
            util,used,watts=map(float,line.strip().split(","))
            stream.write(json.dumps(dict(unix_time=time.time(),gpu_percent=util,used_mib=used,power_w=watts,
                                         system_available_bytes=psutil.virtual_memory().available))+"\n")
            stream.flush()
            time.sleep(10)
