"""Optional export of the user's own labelled images for that user's board, no transfer here."""
import json,hashlib,zipfile,argparse
from heldout import DATA,HERE
def main():
    p=argparse.ArgumentParser();p.add_argument('--stride',type=int,choices=(1,4,16),default=16)
    args=p.parse_args()
    src=HERE/'reports'/'vision'/'list.jsonl'
    lines=src.read_text(encoding='utf8').splitlines()[::args.stride]
    with zipfile.ZipFile(src.parent/f'owner_private_{len(lines)}.zip','x') as z:
        z.writestr('list.jsonl','\n'.join(lines)+'\n')
        for line in lines:
            r=json.loads(line);f=(DATA/r['path']).resolve()
            if not f.is_relative_to(DATA/'images'):raise ValueError('out of scope')
            b=f.read_bytes()
            if hashlib.sha256(b).hexdigest()!=r['hash']:raise ValueError('image changed')
            z.writestr(r['hash']+'.jpg',b)
if __name__=='__main__':main()
