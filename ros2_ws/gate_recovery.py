"""Stream the most recent raw gate session over the existing pinned SSH connection."""
from pathlib import Path
import sys
import zipfile


def stream(root,out):
    for folder in sorted(root.glob('B3-gate-*'),reverse=True):
        if folder.is_symlink() or not folder.is_dir():
            continue
        files=[]
        for take in sorted(folder.glob('[0-9][0-9][0-9]*_*')):
            if take.is_symlink() or not take.is_dir():
                continue
            files.extend(p for p in sorted(take.iterdir()) if not p.is_symlink() and p.is_file()
                         and (p.name=='take.json' or (p.suffix=='.png' and p.stem.isdigit())))
        count=sum(p.suffix=='.png' for p in files)
        if not count:
            print('Skipping empty session',folder.name,file=sys.stderr)
            continue
        info=folder/'session.json'
        if info.is_file() and not info.is_symlink():
            files.append(info)
        print('Downloading',folder.name,count,'PNG',file=sys.stderr,flush=True)
        with zipfile.ZipFile(out,'w') as z:
            for f in files:
                z.write(f,f.relative_to(folder).as_posix())
        return
    raise SystemExit(3)


if __name__=='__main__':
    stream(Path.home()/'b3_ros2_ws'/'gate_samples',sys.stdout.buffer)
