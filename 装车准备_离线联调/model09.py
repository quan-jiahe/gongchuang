"""Independent repack of Arm Y26MOD01 v1 under the public 63b563bd67d9a6ee5276bf7eeb563b42786c1a54
yolo26-raspberry-pi-5/src/converter/{model_format,model_contract}.py specification.
Not a checkpoint conversion; derived solely from the fixed, known 480 artifact. Preserves every weight byte.
"""
from pathlib import Path
import struct,hashlib,json,copy
REF='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2'
CHK='dab75e95a301c6178b2c21b45d1c5dae0c94f726f0f6dd148a3fd789955f8f6e'
SLOTS=208
def sha(x):return hashlib.sha256(x).hexdigest()
def align(n):return (n+63)&~63
def parse(data,res):
    header=struct.unpack_from('<8sIIIIQ',data)
    start=align(64+SLOTS*16)
    if header!=(b'Y26MOD01',1,res,80,SLOTS,start) or any(data[32:64]):raise ValueError('not expected Arm file')
    result=[];last=start
    for i in range(SLOTS):
        pos,size=struct.unpack_from('<QQ',data,64+16*i)
        if pos!=align(last) or size==0 or size%4 or any(data[last:pos]) or pos+size>len(data):
            raise ValueError('bad slot '+str(i))
        result.append(data[pos:pos+size])
        last=pos+size
    if last!=len(data):raise ValueError('trailing bytes')
    return tuple(result)
def serialize(slots,res):
    if len(slots)!=SLOTS or res not in (320,480):raise ValueError('wrong configuration')
    block=bytearray(align(64+16*len(slots)))
    struct.pack_into('<8sIIIIQ',block,0,b'Y26MOD01',1,res,80,len(slots),len(block))
    for i,w in enumerate(slots):
        block.extend(bytes(align(len(block))-len(block)))
        struct.pack_into('<QQ',block,64+16*i,len(block),len(w))
        block.extend(w)
    return bytes(block)
def derive(folder):
    data=(folder/'model.bin').read_bytes()
    manifest=json.loads((folder/'manifest.json').read_bytes())
    source=manifest['model']
    if (sha(data)!=REF or source['checkpoint_sha256']!=CHK or manifest['artifact']['sha256']!=REF or
        source['input_shape']!=[1,3,480,480] or source['output_shape']!=[1,84,4725] or
        source['target']['thread_count']!=4 or len(source['class_names'])!=80 or
        source['class_names'][:6]!=['bluequ','redqu','hexin','putong','shuangyuan','danger']):
        raise ValueError('source contract changed')
    slots=parse(data,480)
    if serialize(slots,480)!=data:raise ValueError('480 roundtrip failed')
    trial=serialize(slots,320)
    if parse(trial,320)!=slots or data[:12]!=trial[:12] or data[16:]!=trial[16:]:
        raise ValueError('weight mismatch')
    m=copy.deepcopy(manifest)
    m['model']['input_shape']=[1,3,320,320];m['model']['target']['input_shape']=[1,3,320,320]
    m['model']['output_shape']=[1,84,sum((320//s)**2 for s in (8,16,32))]
    m['artifact'].update(sha256=sha(trial),bytes=len(trial))
    evidence=dict(checkpoint=CHK,arm480=REF,arm320=sha(trial),weight_sha256=sha(b''.join(slots)),
                  identical_weight_slots=len(slots),roundtrip_480=True,positions320=m['model']['output_shape'][2])
    return trial,(json.dumps(m,sort_keys=True,separators=(',',':'))+'\n').encode(),evidence
if __name__=='__main__':
    from heldout import DATA
    print(derive(DATA.parent/'runs/b3_arm_yolo26n_480')[2])
