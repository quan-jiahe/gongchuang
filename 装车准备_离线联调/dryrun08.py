"""Board self-test of a concrete rescue_vision.py. No serial import or connection, no camera frames saved."""
import time,sys,os,importlib.util,json,contextlib,io,hashlib
from pathlib import Path

def run(path,root,planned):
    sys.path[:0]=[str(root),str(root/'arm-runtime'/'py')]
    sys.modules['serial']=None
    spec=importlib.util.spec_from_file_location('b3_guard08_smoke',path)
    app=importlib.util.module_from_spec(spec);sys.modules[spec.name]=app
    spec.loader.exec_module(app)
    from rescue_uart import Team
    import types
    legacy='--detect-only' not in path.read_text(encoding='utf-8-sig')
    old_factory=app.open_detector;old_process=app.process_frames;old_assess=app.assess
    counters=dict(frames=0,packets=0,detector=None,observed_boxes=0)
    def forbidden(*a,**kw):raise RuntimeError('UART forbidden')
    app.run_uart=forbidden
    @contextlib.contextmanager
    def checked_factory(args):
        if not args.sequential_camera or not (getattr(args,'detect_only',False) or args.port=='__MEMORY_ONLY__'):
            raise RuntimeError('observation-only gate failed')
        with old_factory(args) as det:
            counters['detector']=type(det).__name__
            if counters['detector']!=planned:raise RuntimeError('unexpected detector '+counters['detector'])
            yield det
    def process(state,args,sequential=False):
        def check(im,ds,*a,**kw):
            if im.shape!=(480,640,3):raise RuntimeError('camera shape mismatch')
            counters['observed_boxes']+=len(ds)
            report=old_assess(im,ds,*a,**kw)
            for mode in app.Mode:
                for team in Team:
                    v=old_assess(im,ds,app.Command(mode,team),mode==app.Mode.FIRST_GREEN,
                                 args.inbox,args.danger_roi,args.material_side,black_target_confidence=args.black_target_confidence)
                    packet=app.encode_report(mode,v)
                    if len(packet)!=11 or packet[0]!=170 or packet[10]!=85 or (sum(packet[1:9])&255)!=packet[9]:
                        raise RuntimeError('invalid report')
                    counters['packets']+=1
            counters['frames']+=1
            if counters['frames']>=45:state.stop.set()
            return report
        app.assess=check
        return old_process(state,args,sequential=sequential)
    app.process_frames=process;app.open_detector=checked_factory
    argv=['--detect-only','--sequential-camera','--model',str(root/'b3_arm_yolo26n_480'),'--imgsz','480',
          '--arm-runtime',str(root/'arm-runtime/lib/libarm-yolo26n.so.0'),'--labels','putong','hexin','shuangyuan','danger']
    argv+=['--black-target-confidence','0.28']
    if legacy:
        # The hash-verified older version lacks --detect-only. Never open a real port.
        class MemoryOnly:
            def __init__(self,port,*args,**kw):
                if port!='__MEMORY_ONLY__':raise RuntimeError('expected sentinel port')
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,*args):raise RuntimeError('UART read forbidden')
            def write(self,*args):raise RuntimeError('UART write forbidden')
        def wait_for_detections(port,state,*a,**kw):
            if not isinstance(port,MemoryOnly):raise RuntimeError('not memory-only')
            state.set_command(app.Command(app.Mode.FIRST_GREEN,Team.RED),time.monotonic())
            deadline=time.monotonic()+65
            while not state.stop.wait(.025):
                if state.error is not None:raise RuntimeError(f'worker: {state.error}')
                if time.monotonic()>deadline:raise RuntimeError('no frames')
        sys.modules['serial']=types.SimpleNamespace(Serial=MemoryOnly)
        app.run_uart=wait_for_detections
        argv.remove('--detect-only');argv+=['--port','__MEMORY_ONLY__']
        counters['entry_path']='reviewed_pre_demo01_memory_only'
    else:counters['entry_path']='detect_only'
    with contextlib.redirect_stdout(io.StringIO()):status=app.main(argv)
    if status!=0 or counters['frames']!=45 or counters['packets']!=270:raise RuntimeError(f'dry run failed rc={status} {counters}')
    counters['uart']='disabled'
    print('GUARD08_SMOKE '+json.dumps(counters),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
