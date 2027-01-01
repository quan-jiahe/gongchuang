"""Windows or Pi local simulation; opens a browser only, no hardware."""
from threading import Timer
import webbrowser
from dashboard import ROOT, Camera, Hub, MockBoard, make_server, validated
hub=Hub(MockBoard(),validated(ROOT/'config_demo.json'),True,True)
cam=Camera(demo=True)
with make_server(0,hub,cam) as server:
    url=f'http://127.0.0.1:{server.server_port}'
    print('模拟预览，无实物。关闭此窗口停止本地预览： '+url,flush=True)
    hub.spawn()
    t=Timer(.4,lambda:webbrowser.open(url));t.daemon=True;t.start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:hub.cut.set()
