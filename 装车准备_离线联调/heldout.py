"""Read the two existing split lists, never infer validation membership from directory names."""
import collections, hashlib, json, time, os
from pathlib import Path
import statistics
HERE=Path(__file__).resolve().parent
DATA=(HERE.parent/'板端与视觉'/'Dataset').resolve()
def verified():
    def rows(key):
        paths=[]
        for line in (DATA/f'b3_{key}.txt').read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            f=(DATA/line.strip()).resolve()
            if not f.is_relative_to(DATA/'images') or not f.is_file():raise ValueError(f)
            paths.append(f)
        if len(set(paths))!=len(paths):raise ValueError('duplicate paths in '+key)
        return paths
    def clip(f):return f.stem.split('_Pro_')[0]
    def digest(f):return hashlib.sha256(f.read_bytes()).digest()
    train,val=rows('train'),rows('val')
    train_vid=set(map(clip,train));val_vid=set(map(clip,val))
    train_set=set(train);train_hash={digest(f) for f in train}
    skipped=collections.Counter();samples=[];used=set();stats=collections.defaultdict(collections.Counter)
    for f in val:
        sha=digest(f)
        if f in train_set or sha in train_hash:skipped['training_duplicate']+=1;continue
        if sha in used:skipped['val_duplicate']+=1;continue
        labels=(DATA/'labels'/f.relative_to(DATA/'images')).with_suffix('.txt')
        if not labels.is_file():skipped['unlabelled']+=1;continue
        boxes=[]
        for line in labels.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            k,x,y,w,h=map(float,line.split())
            if not (k in range(6) and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):raise ValueError(labels)
            if k>=2:
                boxes.append([int(k),(x-w/2)*640,(y-h/2)*480,(x+w/2)*640,(y+h/2)*480])
                stats[clip(f)][int(k)]+=1
        samples.append(dict(path=f.relative_to(DATA).as_posix(),clip=clip(f),hash=sha.hex(),gt=boxes))
        used.add(sha)
    stats=dict(train=len(train),val=len(val),different_train_bytes=len(train_hash),names_intersect=len(train_set & set(val)),
               excluded=dict(skipped),kept=len(samples),train_clips=len(train_vid),validation_clips=len(val_vid),
               shared_clips=len(train_vid&val_vid),instances={k:dict(v) for k,v in stats.items()})
    return samples,stats
def main():
    dst=HERE/'reports'/'vision';dst.mkdir(exist_ok=True)
    samples,stats=verified()
    (dst/'split.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    (dst/'list.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in samples),encoding='utf8')
    print(json.dumps(stats),flush=True)
if __name__=='__main__':main()
