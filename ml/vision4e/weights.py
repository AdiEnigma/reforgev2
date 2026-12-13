"""Official publisher checkpoints, separate from the dataset tree."""
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    "small": ("facebook/sam2.1-hiera-small","ee5bba1d82bb8749febdf90f45e84b687142ba03",
              "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60"),
    "depth": ("depth-anything/Depth-Anything-V2-Small-hf","5426e4f0f36572d16453bbda7a8389317b1bef99",
              "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"),
}


def weights(name):
    folder = ROOT/"ml/pretrained/phase4e"/name
    folder.mkdir(parents=True,exist_ok=True)
    if name=="tiny":
        meta = folder/"revision.json"
        if not meta.exists():
            with urlopen("https://huggingface.co/api/models/facebook/sam2.1-hiera-tiny?blobs=true",timeout=30) as response:
                obj=json.load(response)
            checksum=next(s["lfs"]["sha256"] for s in obj["siblings"] if s["rfilename"]=="model.safetensors")
            meta.write_text(json.dumps(["facebook/sam2.1-hiera-tiny",obj["sha"],checksum]))
        SPECS[name]=json.loads(meta.read_bytes())
    repo,rev,checksum=SPECS[name]
    for file in ("config.json","preprocessor_config.json","model.safetensors"):
        target=folder/file
        temp=target.with_suffix(target.suffix+".partial")
        if not target.exists():
            with urlopen(f"https://huggingface.co/{repo}/resolve/{rev}/{file}",timeout=120) as response, temp.open("wb") as out:
                shutil.copyfileobj(response,out,1024*1024)
        path=target if target.exists() else temp
        if file.endswith(".json"):
            json.loads(path.read_bytes())
        else:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=checksum:
                    raise ValueError(f"Checksum failed for {path}")
        if path==temp:
            temp.replace(target)
    return folder


if __name__=="__main__":
    for name in ("small","depth"):
        print(weights(name),flush=True)
