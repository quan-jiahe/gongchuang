"""Executed on the user's own Pi only, after a checked OpenSSH login; temporary cwd."""
import os,sys,time,shutil,json,hashlib,subprocess
from pathlib import Path
def out(msg):print(msg,flush=True)
def cmd(argv):
    q=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=8)
    return q.stdout.strip()
def main():
    m=Path('/proc/device-tree/model').read_bytes().strip(b'\0').decode()
    out(m)
    if 'Raspberry Pi 5' not in m:raise SystemExit('Not the expected Pi 5; stopping')
    root=Path.home()/'b3_rescue'/'vision_final'
    exe=root.parent/'venv'/'bin'/'python'
    model=root/'b3_arm_yolo26n_480'/'model.bin'
    if not all(p.is_file() for p in [model,exe,root/'arm-runtime/lib/libarm-yolo26n.so.0',root/'rescue_perception.py']):
        raise SystemExit('Expected vision_final files not present. No changes made.')
    if hashlib.sha256(model.read_bytes()).hexdigest()!='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2':
        raise SystemExit('Board model differs from project. Comparison skipped.')
    if not all(shutil.which(p) for p in ['fuser','vcgencmd','v4l2-ctl']):raise SystemExit('Missing board preflight tools')
    out(cmd(['vcgencmd','get_throttled']));out(cmd(['vcgencmd','measure_temp']))
    out(cmd(['v4l2-ctl','--list-devices']))
    camera='/dev/video0'
    if not Path(camera).exists():raise SystemExit('No /dev/video0')
    if subprocess.run(['fuser',camera],capture_output=True).returncode!=1:raise SystemExit('Camera busy or inaccessible; not stopping services.')
    info=cmd(['v4l2-ctl','-d',camera,'--all'])
    if 'uvcvideo' not in info.lower():raise SystemExit('No USB UVC camera at /dev/video0')
    out('\n'.join(l for l in info.splitlines() if any(k in l for k in ['Driver name','Width/Height','Pixel Format','Frames per second','Card type'])))
    modes=cmd(['v4l2-ctl','-d',camera,'--list-formats-ext']);out(modes[:3800])
    env=dict(os.environ,OMP_WAIT_POLICY='PASSIVE',PYTHONDONTWRITEBYTECODE='1',YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(Path.cwd()/'config'))
    for desc,profiles,extras in [('baseline','base fast fast base',[]),('capture','base-latest latest fast base',[]),
                                  ('thread1','fast base fast base',['--cv-threads','1'])]:
        out('=== '+desc+' ===')
        p=subprocess.run([str(exe),'-B','-u','pi_bench.py','--profiles',*profiles.split(),'--frames','128','--warmup','26',*extras],
            timeout=130,env=env,check=True)
        time.sleep(1)
    out('DONE | no UART, no changes to production model or service')
if __name__=='__main__':main()
