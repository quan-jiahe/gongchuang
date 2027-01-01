#!/usr/bin/env python3
"""Pi-local UI. Real UART/camera are opt-in, SW1 (PD3) inhibits all outputs."""
import argparse
from contextlib import ExitStack
import hmac
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import urllib.parse
import wire as w
from camera import Camera
from service import Hub,MockBoard,validated

ROOT=Path(__file__).resolve().parent
PAGE=(ROOT/'static/index.html').read_bytes()
JS=(ROOT/'static/app.js').read_bytes()
CSS=(ROOT/'static/style.css').read_bytes()

def make_server(port,hub,cam):
    token=secrets.token_urlsafe(28)
    allowed=set()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.0'
        def log_message(self,*a):pass
        def setup(self):
            super().setup();self.request.settimeout(2)
        def sendbuf(self,data,c='application/json; charset=utf-8',status=200,filename=None,extra=None):
            self.send_response(status)
            self.send_header('Content-Type',c)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cross-Origin-Resource-Policy','same-origin')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            if filename:self.send_header('Content-Disposition',f'attachment; filename={filename}')
            if extra:
                for k,v in extra.items():self.send_header(k,str(v))
            self.end_headers()
            if data:
                try:self.wfile.write(data)
                except (BrokenPipeError,ConnectionResetError):pass
        def js(self,obj,status=200):
            self.sendbuf(json.dumps(obj,ensure_ascii=False,allow_nan=False).encode(),status=status)
        def host_ok(self):
            if self.headers.get('Host') not in allowed or self.headers.get('Sec-Fetch-Site') in ('cross-site','same-site'):
                self.js({'error':'仅允许本机同源页面'},403);return False
            return True
        def do_GET(self):
            if not self.host_ok():return
            route=urllib.parse.urlsplit(self.path).path
            if route=='/':
                self.sendbuf(PAGE.replace(b'__TOKEN__',token.encode()),'text/html; charset=utf-8')
            elif route=='/favicon.ico':self.sendbuf(b'',status=204)
            elif route=='/app.js':self.sendbuf(JS,'text/javascript; charset=utf-8')
            elif route=='/style.css':self.sendbuf(CSS,'text/css; charset=utf-8')
            elif route=='/api/state':
                obj=hub.state();_,age,label=cam.sample()
                obj.update(camera_age=age,camera_label=label)
                self.js(obj)
            elif route=='/serial-diagnostics.json':
                d=hub.state()
                self.js({k:d[k] for k in ('app_revision','up','fw','age','msg','link_state','aux_msg','serial_stats','elapsed_src','link_events','sw1_down','mcu','mcu_age_ms','probe_in_ms')})
            elif route=='/api/frame':
                data,age,_=cam.sample()
                if not data:self.sendbuf(b'',status=204)
                else:self.sendbuf(data,'image/svg+xml' if cam.demo else 'image/jpeg',
                                  extra={'X-Frame-Age': '-' if age is None else age})
            elif route in ('/telemetry.csv','/starts.csv'):
                self.sendbuf(hub.csv_text(route=='/starts.csv').encode('utf8'),'text/csv; charset=utf-8',filename=route[1:])
            else:self.js({'error':'不存在'},404)
        def do_POST(self):
            if not self.host_ok():return
            if self.headers.get('Origin')!='http://'+self.headers.get('Host','') or not hmac.compare_digest(self.headers.get('X-B3-CSRF',''),token):
                self.js({'error':'请求没有本页面授权'},403);return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<=size<=1400 or self.headers.get('Content-Type','').split(';',1)[0]!='application/json':
                    raise ValueError('无效请求内容')
                b=json.loads(self.rfile.read(size) or b'{}')
                if type(b) is not dict:raise ValueError('需 JSON 对象')
                route=urllib.parse.urlsplit(self.path).path
                if route=='/api/prepare':data=hub.permit()
                elif route=='/api/action':data=hub.action(b)
                elif route=='/api/keep':data=hub.keep(b)
                elif route=='/api/stop':data=hub.stop()
                elif route=='/api/mark':data=hub.mark()
                elif route=='/api/sim-key' and hub.demo:
                    with hub.lock:hub.board.key=b.get('pressed') is True
                    data={'text':'模拟 SW1 (PD3)；未触碰硬件'}
                else:self.js({'error':'不存在'},404);return
                self.js(data)
            except (w.Fault,OSError,ValueError,TypeError,KeyError) as e:self.js({'error':str(e)},409)
    svc=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    local=svc.server_port
    allowed.update((f'127.0.0.1:{local}',f'localhost:{local}'))
    svc.camera_source=cam
    return svc

def main():
    p=argparse.ArgumentParser(description='B3 Pi 台架上位机，默认离线，端口仅在本机')
    p.add_argument('--port',type=int,default=8765,help='HTTP 本地端口')
    p.add_argument('--demo',action='store_true',help='纯模拟，禁止实际摄像头或串口')
    p.add_argument('--uart',help='实际 UART，例 /dev/ttyAMA0')
    p.add_argument('--camera',help='USB 相机，例 /dev/video0')
    p.add_argument('--enable-control',action='store_true',help='需匹配固件，SW1 按下停机')
    p.add_argument('--config',type=Path)
    a=p.parse_args()
    if a.demo and (a.uart or a.camera or a.enable_control or a.config):
        p.error('--demo 与真实设备、真实配置互斥')
    if a.enable_control and not a.uart:p.error('启用控制需显式指定已确认的 UART')
    try:config=validated(a.config or ROOT/('config_demo.json' if a.demo else 'config.example.json'))
    except (OSError,ValueError,TypeError,KeyError,w.Fault) as e:p.error(f'配置不正确：{e}')
    with ExitStack() as stack:
        try:board=MockBoard() if a.demo else stack.enter_context(w.line(a.uart)) if a.uart else None
        except (OSError,w.Fault) as e:p.error(f'无法打开串口，不会自动改用其他端口：{e}')
        cam=Camera(a.camera,a.demo)
        hub=Hub(board,config,a.enable_control or a.demo,a.demo)
        app=make_server(a.port,hub,cam)
        thread=hub.spawn()
        print(f'http://127.0.0.1:{app.server_port}  '+('模拟，不接硬件' if a.demo else '控制已开启；按下 SW1 (PD3) 停机' if a.enable_control else '控制未开启'),flush=True)
        try:app.serve_forever()
        except KeyboardInterrupt:pass
        finally:
            hub.cut.set();cam.done.set();thread.join(.75)
            try:hub.stop()
            except (w.Fault,OSError):pass
            app.server_close()

if __name__=='__main__':main()
