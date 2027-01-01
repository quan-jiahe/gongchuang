"""Strictly local Pi deployment. ATOMIC TARGET: vision_final/rescue_vision.py only. No service or UART operations."""
import ast,hashlib,io,json,os,re,shutil,stat,subprocess,sys,tempfile,time,signal,traceback
from pathlib import Path
M='3de148fbc2a8256463336f8602a9fb9ba1b8c339b92222b625ae43b61d5d6fa2'
HERE=Path(__file__).resolve().parent
R=Path.home()/'b3_rescue'/'vision_final'
FILES=('rescue_vision.py','rescue_perception.py','rescue_uart.py')
def log(event,**kw):print(json.dumps(dict(stage=event,**kw),ensure_ascii=True),flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def syntax(b):return sha(ast.dump(ast.parse(b)).encode())
def safe(path):
    if not path.is_file() or path.is_symlink() or path.resolve()!=path or path.stat().st_nlink!=1:
        raise RuntimeError('unexpected file type '+path.name)
    return path
def change(b,fragment):
    raw=b.decode('utf-8-sig');bom=b[:3] if b.startswith(b'\xef\xbb\xbf') else b''
    nl='\r\n' if '\r\n' in raw else '\n'
    anchor='@contextmanager'+nl+'def open_detector(args):'
    old='yield ArmDetector(session, args.labels, args.imgsz)'
    if raw.count(anchor)!=1 or raw.count(old)!=1 or '_b3_guard07' in raw:raise ValueError('unsupported source layout')
    result=raw.replace(anchor,fragment.decode('utf8').replace('\n',nl)+nl+anchor).replace(old,'yield _b3_guard07(session, args)')
    out=bom+result.encode('utf8');compile(out,'rescue_vision.py','exec')
    return out
def atomic(path,data,mode):
    # File and temporary inode live on the same volume; rollback never relies on remote shell commands.
    fd,name=tempfile.mkstemp(dir=path.parent,prefix='.guard08_',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as fp:
            fp.write(data);fp.flush();os.fsync(fp.fileno())
        os.chmod(name,mode)
        if Path(name).read_bytes()!=data:raise IOError('temporary file mismatch')
        os.replace(name,path)
        if os.name=='posix':
            dfd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(dfd)
            finally:os.close(dfd)
    finally:
        if os.path.isfile(name):Path(name).unlink()
def check_sources(root,files):
    for f in FILES[1:]:
        b=safe(root/f).read_bytes()
        if syntax(b)!=syntax(files['ref/'+f]):raise ValueError('reference differs '+f+' '+sha(b))
    if sha((root/'b3_arm_yolo26n_480'/'model.bin').read_bytes())!=M:raise ValueError('original weights changed')
def startup(root):
    import fcntl
    if not root.is_dir() or root.resolve()!=root or os.geteuid()==0:raise RuntimeError('unsafe root or root account')
    if b'Raspberry Pi 5' not in Path('/proc/device-tree/model').read_bytes():raise RuntimeError('wrong board')
    if not all(p.is_file() for p in (root/'arm-runtime/lib/libarm-yolo26n.so.0',root/'b3_arm_yolo26n_480/manifest.json',root.parent/'venv/bin/python')):
        raise RuntimeError('missing ARM runtime')
    fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    demo=root/'demo01.sh';s=demo.read_text(encoding='utf8') if demo.is_file() else ''
    log('inventory',entry='~/b3_rescue/vision_final/rescue_vision.py',demo_exists=demo.is_file(),
        demo_uses_entry='rescue_vision.py' in s,demo_uses_ARM='--arm-runtime' in s,
        ncnn_dirs=[d.name for d in root.glob('*ncnn_model') if d.is_dir()],weights_sha256=M)
    if s and ('rescue_vision.py' not in s or '--arm-runtime' not in s):raise RuntimeError('unexpected Demo entry')
    return fd
def idle(root,camera=True):
    if not shutil.which('pgrep'):raise RuntimeError('cannot inspect running programs')
    p=subprocess.run(['pgrep','-f',r'(^|[[:space:]/])(rescue_vision\.py|demo01\.sh|preview_b3(_416)?_web\.py)([[:space:]]|$)'],capture_output=True,text=True,timeout=5)
    if p.returncode!=1:raise RuntimeError('vision or preview already active, no process stopped')
    active=[]
    for opt in ([],['--user']):
        try:
            q=subprocess.run(['systemctl',*opt,'list-units','--type=service','--state=running','--plain','--no-legend','--no-pager'],capture_output=True,text=True,timeout=5)
        except (OSError,subprocess.TimeoutExpired):continue
        if q.returncode==0:
            active.extend(row.split()[0] for row in q.stdout.splitlines() if row and re.search(r'(b3[-_].*(vision|rescue)|rescue[-_]vision|demo01|vision[-_]final)',row.split()[0],re.I))
    if active:raise RuntimeError('active vision service; not stopping it: '+str(active))
    if camera:
        if not Path('/dev/video0').is_char_device():raise RuntimeError('USB camera absent')
        if subprocess.run(['fuser','/dev/video0'],capture_output=True,timeout=5).returncode!=1:raise RuntimeError('camera busy or inaccessible')
        cam=subprocess.run(['v4l2-ctl','-d','/dev/video0','--all'],capture_output=True,text=True,timeout=6)
        if cam.returncode or 'uvcvideo' not in cam.stdout.lower():raise RuntimeError('not UVC')
        temp=float(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000
        flags=subprocess.check_output(['vcgencmd','get_throttled'],text=True,timeout=5).strip().split('=')[-1]
        if temp>=78 or int(flags,16)&15:raise RuntimeError('thermal/power issue')
        log('idle',usb='UVC',temperature=temp,flags=flags,running_known_vision=False)
def smoke(path,root):
    env=dict(os.environ,OMP_WAIT_POLICY='PASSIVE',PYTHONDONTWRITEBYTECODE='1',YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(HERE),PYTHONPATH=str(root/'arm-runtime/py'))
    # Only the isolated inspector launches the application's --detect-only branch, with serial imports disabled.
    p=subprocess.run([str(root.parent/'venv/bin/python'),'-B','-u',str(HERE/'dryrun08.py'),str(path),str(root),'GuardedSplit'],
                    cwd=root,env=env,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=90)
    if p.returncode:raise RuntimeError('USB detect-only failed: '+p.stderr[-900:])
    row=next((json.loads(v[14:]) for v in p.stdout.splitlines() if v.startswith('GUARD08_SMOKE ')),None)
    if not row or row['uart']!='disabled' or row['frames']!=45 or row['packets']!=270:raise RuntimeError('missing or incomplete verification')
    log('smoke',entry=path.name,**row)
def work(root,files,action,check=idle,test=smoke):
    entry=safe(root/'rescue_vision.py');initial=entry.read_bytes()
    if os.name=='posix' and entry.stat().st_uid!=os.geteuid():raise RuntimeError('entry not owned by current user')
    mode=stat.S_IMODE(entry.stat().st_mode)
    backup=root.parent/'guard07_backup_A'
    if backup.resolve()!=backup:raise RuntimeError('unexpected backup link')
    original=backup/'rescue_vision.py'
    if original.exists():
        old=safe(original).read_bytes()
    else:old=initial
    legacy=files['ref/pre_demo01.py']
    if sha(legacy)!='83390a283b5f99588691761ad7344ca48d4c8ddd9601065fff774c61305a4e5b':
        raise ValueError('legacy source not verified')
    if old!=legacy and syntax(old)!=syntax(files['ref/rescue_vision.py']):
        log('source_rejected',sha=sha(old),diagnostic='different vision source; no blind overwrite')
        raise RuntimeError('unsupported rescue_vision.py version')
    log('verified_source',version='pre_demo01_exact' if old==legacy else 'pc_reference',bytes=len(old))
    patched=change(old,files['fragment.txt'])
    if initial not in (old,patched):raise RuntimeError('entry changed since installation; no overwrite')
    log('plan',action=action,before=sha(initial),original=sha(old),candidate=sha(patched))
    check(root,action!='R')
    if action=='R':
        if initial==old:log('already_original');return
        if safe(entry).read_bytes()!=patched or not original.exists():raise RuntimeError('unable to revert')
        atomic(entry,old,mode)
        if entry.read_bytes()!=old:raise RuntimeError('restore hash mismatch')
        log('restored',sha=sha(old));return
    if action!='Y':raise ValueError('invalid action')
    check_sources(root,files)
    if initial==patched:
        test(entry,root);log('already_installed',sha=sha(initial));return
    backup.mkdir(exist_ok=True,mode=0o700)
    # Preserve the exact launch command / per-project config, with originals left in place.
    for f in FILES+('demo01.sh',):
        src=root/f
        if not src.exists():continue
        dst=backup/f;b=safe(src).read_bytes()
        if dst.exists():
            if safe(dst).read_bytes()!=b:raise RuntimeError('backup conflict: '+f)
        else:atomic(dst,b,stat.S_IMODE(src.stat().st_mode))
    if original.read_bytes()!=old:raise IOError('original backup not verified')
    log('backed_up',path='~/b3_rescue/guard07_backup_A',sha=sha(old))
    # Test the exact patched bytes before replacing the entry.
    with tempfile.TemporaryDirectory(prefix='.guard08_preview_',dir=root) as d:
        preview=Path(d)/'candidate08.py'
        atomic(preview,patched,mode);test(preview,root)
    check(root,True);check_sources(root,files)
    if safe(entry).read_bytes()!=old:raise RuntimeError('entry changed before swap')
    try:
        atomic(entry,patched,mode)
        if entry.read_bytes()!=patched:raise IOError('post-install hash mismatch')
        test(entry,root)
        check_sources(root,files)
        if safe(entry).read_bytes()!=patched:raise IOError('installed source changed during verification')
        log('installed',sha=sha(patched),backup='~/b3_rescue/guard07_backup_A/rescue_vision.py',automatic_start=False,uart=False)
    except BaseException:
        if safe(entry).read_bytes()==patched:
            atomic(entry,old,mode)
            if entry.read_bytes()!=old:raise RuntimeError('automatic restore failed')
            log('auto_restored',sha=sha(old))
        raise

def main(z,action):
    files={k:z.read(k) for k in ['fragment.txt','ref/pre_demo01.py']+['ref/'+n for n in FILES]}
    def interrupted(*a):raise InterruptedError('deployment interrupted')
    for name in ('SIGHUP','SIGTERM','SIGINT'):
        if hasattr(signal,name):signal.signal(getattr(signal,name),interrupted)
    lock=startup(R)
    try:work(R,files,action)
    finally:os.close(lock)
