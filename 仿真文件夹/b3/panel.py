"""Chinese control panel. Physics in this process is independent from SB3's workers."""
import json
import multiprocessing as mp
import time
import tkinter as tk

import mujoco as mj
import numpy as np
from PIL import Image, ImageTk

from .cli import train, plan, action, env_options
from .env import Rescue
from .feed import Actor

BG, PANEL, FG, MUTED, ACCENT = '#111923', '#1d2936', '#edf4fc', '#a3b5c7', '#6fe3bc'
CAM = dict(free='自由', orbit='全场', top='俯视', follow='跟车', camera='车载', detail='近看总装')
STAGES = dict(solo='单绿块热身', approach='靠近目标', match='完整赛场')
END = dict(first_trip='首趟违规', stationary='静止超时', danger_out='危险块出界',
           danger_zone='危险块触区', overload='超载', mixed_casualty='混运伤员',
           loss_of_control='车辆失控', cleared='全部送达', time='时间到',
           start_timeout='发车超时', respawn_failed='放回失败')


class Panel:
    def __init__(self, root, env, a):
        self.root, self.env, self.a = root, env, a
        self.training = a.mode == 'train'
        self.active = True
        self.paused = False
        self.pending_stop = False
        self.proc = self.stop = self.actor = self.policy = None
        self.status = {}
        self.generation = self.refreshes = self.frames = self.acted = 0
        self.last_draw = self.last_poll = self.last_step = 0
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.distance = 4.8
        self.cam.azimuth, self.cam.elevation = 90, -58
        self.cam.lookat[:] = 0
        self.camera = a.camera
        self.reset()
        title = '更新策略预览' if self.training else ('已保存策略' if a.policy else '赛场演示')
        root.title('B3 智能救援  ·  ' + title)
        root.configure(bg=BG)
        root.resizable(False, False)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.size = max(480, min(710, root.winfo_screenheight()-155, root.winfo_screenwidth()-398))
        if a.ui_check:
            self.size = 480
        self.image = tk.Label(root, bd=0, bg=BG, cursor='fleur')
        self.image.pack(side='left', padx=(14, 8), pady=14)
        self.image.bind('<Button-1>', lambda e: setattr(self, 'xy', (e.x, e.y)))
        self.image.bind('<B1-Motion>', self.drag)
        self.image.bind('<MouseWheel>', self.zoom)
        side = tk.Frame(root, bg=BG, width=328)
        side.pack(side='left', padx=(9, 17), pady=12, fill='y')

        def label(text='', color=FG, size=14, bold=False, margin=2):
            item = tk.Label(side, text=text, font=('Microsoft YaHei UI', -size, 'bold' if bold else 'normal'),
                            bg=BG, fg=color, justify='left', anchor='w', wraplength=322)
            item.pack(fill='x', pady=margin)
            return item

        self.title = label(title, ACCENT, 25, True)
        label('B3  智能救援   /   ' + STAGES[a.stage], MUTED, 15)
        self.phase = label('', FG, 18, True, 6)
        self.progress = tk.Canvas(side, height=6, width=322, bg=PANEL, highlightthickness=0)
        self.progress.pack(pady=4)
        self.gpu = label('', MUTED, 13)
        self.metrics = label('', FG, 14, False, 5)
        self.version = label('', ACCENT, 14)
        self.score = label('', FG, 17, True, 6)
        self.playback = label('', MUTED, 14)
        self.camera_label = label('', FG, 15, True, 6)

        def row():
            bar = tk.Frame(side, bg=BG)
            bar.pack(fill='x', pady=3)
            return bar

        def button(bar, name, callback, accent=False):
            btn = tk.Button(bar, text=name, command=callback, font=('Microsoft YaHei UI', -14),
                            bg=ACCENT if accent else PANEL, fg=BG if accent else FG, bd=0,
                            activebackground='#90b4ce', relief='flat', cursor='hand2', pady=6)
            btn.pack(fill='x', side='left', expand=True, padx=2)
            return btn

        bar = row()
        self.pause_btn = button(bar, '暂停预览  P', self.toggle, True)
        button(bar, '重开  R', self.reset)
        button(bar, '切换视角  C', self.cycle)
        bar = row()
        if self.training:
            self.stop_btn = button(bar, '保存并停止训练', self.save_stop)
        button(bar, '关闭预览' if self.training else '关闭窗口', self.close)
        if self.training:
            label('独立仿真，按更新切换权重。暂停或关闭预览不停止训练；训练结束后可继续观察。', MUTED, 13, False, 4)
        else:
            label('自由视角可用鼠标拖动旋转、滚轮缩放。按 C 切换到跟车、车载或总装特写。', MUTED, 13, False, 4)
        root.bind('<KeyPress>', self.key)
        self.text()
        self.draw()

    def reset(self):
        self.obs, self.info = self.env.reset(seed=self.a.seed)
        self.finish_at = None
        self.last_step = time.monotonic()

    def drag(self, event):
        if self.camera == 'free' and hasattr(self, 'xy'):
            self.cam.azimuth -= .4 * (event.x - self.xy[0])
            self.cam.elevation = np.clip(self.cam.elevation - .35 * (event.y - self.xy[1]), -89, -3)
            self.xy = (event.x, event.y)
            self.last_draw = 0

    def zoom(self, event):
        if self.camera == 'free':
            self.cam.distance = np.clip(self.cam.distance * .88 ** (event.delta / 120), .35, 12)
            self.last_draw = 0

    def key(self, event):
        mapping = {'p': self.toggle, 'r': self.reset, 'c': self.cycle}
        if event.keysym.lower() in mapping:
            mapping[event.keysym.lower()]()

    def toggle(self):
        self.paused = not self.paused
        self.pause_btn.configure(text='继续预览  P' if self.paused else '暂停预览  P')
        self.last_step = time.monotonic()

    def cycle(self):
        names = list(CAM)
        self.camera = names[(names.index(self.camera) + 1) % len(names)]
        self.last_draw = 0

    def close(self):
        self.active = False
        self.root.withdraw()

    def save_stop(self):
        if self.proc is not None and self.proc.is_alive():
            self.pending_stop = True
            self.stop.set()
            self.stop_btn.configure(text='正在保存…', state='disabled')

    def poll(self):
        path = self.a.run / 'progress.json'
        try:
            state = json.loads(path.read_bytes())
            if state['version'] > self.generation:
                actor = Actor((self.a.run / 'actor.npz').read_bytes())
                if actor.step >= state['version']:
                    self.actor = actor
                    self.generation = actor.step
                    self.refreshes += 1
                    print(f'[预览] 已载入第 {actor.step:,} 步更新后的 PPO 策略', flush=True)
            self.status = state
        except (FileNotFoundError, PermissionError):
            return

    def text(self):
        s = self.status
        i = self.info
        if self.training:
            done = s.get('phase') in ('done', 'stopped')
            if done:
                self.stop_btn.configure(text='模型已保存', state='disabled')
            if self.proc is not None and self.proc.exitcode not in (None, 0):
                phase = '训练失败，请查看终端错误'
            elif done:
                phase = '已停止并保存' if s['phase'] == 'stopped' else '训练完成'
            elif self.pending_stop:
                phase = '准备停止'
            else:
                phase = '训练中' if s else '正在启动训练…'
            n, total = s.get('step', 0), s.get('total', self.a.steps)
            ratio = min(1., n / max(1, total))
            self.phase.configure(text=f'{phase}   {n:,} / {total:,} 步')
            self.gpu.configure(text=(f"{s['device']}   {s['name']}\n物理仿真：CPU   ·   {s['fps']:.0f} 步/秒"
                                     if s else '正在初始化 PPO 和并行仿真…'))
            mean = f"均分 {s['score']:.1f}   平均回报 {s['reward']:+.2f}" if 'score' in s else '等待首个完整回合'
            self.metrics.configure(text=f"训练完成 {s.get('episodes', 0)} 回合   ·   近 20 回合\n{mean}")
            lag = max(0, n-self.generation)
            self.version.configure(text=(f"策略第 {self.generation:,} 步   ·   落后约 {lag:,} 步"
                                         if self.actor else '等待首次策略更新，车辆尚未行驶'))
        else:
            ratio = i['elapsed'] / self.a.seconds
            self.phase.configure(text='策略回放' if self.a.policy else '脚本基线  ·  非训练模式')
            self.gpu.configure(text='MuJoCo 物理仿真   ·   500 Hz\n车辆控制   ·   20 Hz')
            self.metrics.configure(text=f"出发位 {i['spawn']}   ·   已送达 {i['delivered']} 个目标")
            self.version.configure(text='首趟：仅可转运单个绿色物资' if i['first_trip'] else '首趟已完成')
        self.progress.delete('all')
        self.progress.create_rectangle(0, 0, 322 * ratio, 6, fill=ACCENT, width=0)
        team = '红方' if i['team'] == 'red' else '蓝方'
        self.score.configure(text=f"预览   {team} {i['score']} : {i['opponent_score']} 对方")
        reason = END.get(i['reason'], '本局结束') if self.finish_at else ''
        state = '已暂停' if self.paused else reason or f"{i['elapsed']:.1f} 秒"
        self.playback.configure(text=f"本局回报 {i['shaped_return']:+.2f}    ·    {state}")
        mesh = 'W05 / V07R20 网格 48 组' if self.env.mesh_count == 48 else (f'实车网格 {self.env.mesh_count} 件' if self.env.mesh_count else '碰撞代理')
        self.camera_label.configure(text=f"视角   {CAM[self.camera]}    /    {mesh}")

    def draw(self):
        view = self.cam if self.camera == 'free' else self.camera
        frame = self.env.render(view, self.size, self.size)
        if self.a.ui_check and self.frames == 0:
            assert np.ptp(frame) > 45, '渲染为空'
        self.photo = ImageTk.PhotoImage(Image.fromarray(frame), master=self.root)
        self.image.configure(image=self.photo)
        self.frames += 1

    def advance(self, now):
        if self.paused or (self.training and self.actor is None):
            return
        if self.finish_at is not None:
            if now >= self.finish_at:
                self.reset()
            return
        if now - self.last_step < self.env.dt / self.a.speed:
            return
        self.last_step = now
        cmd = self.actor(self.obs) if self.training else action(self.env, self.obs, self.policy)
        self.obs, _, term, trunc, self.info = self.env.step(cmd)
        if self.training:
            self.acted = self.generation
        if term or trunc:
            self.finish_at = now + 1.5

    def check(self):
        assert '预览' in self.score.cget('text') and self.frames > 1
        if self.training:
            assert self.status['phase'] == 'done' and self.status['optimizer'] == self.status['device']
            assert self.generation == self.status['step'] == self.acted and self.refreshes >= 1
            if self.a.device == 'cuda':
                assert self.status['optimizer'].startswith('cuda:')
        self.toggle()
        before = self.info['elapsed']
        self.advance(time.monotonic()+2)
        assert self.info['elapsed'] == before and '继续预览' in self.pause_btn.cget('text')
        self.toggle()
        self.cycle()
        self.draw()
        self.root.update_idletasks()
        print('[B3] 中文面板自检通过:', self.title.cget('text'), self.version.cget('text'),
              '| 渲染帧', self.frames, '| 策略刷新', self.refreshes, '|', self.gpu.cget('text'), flush=True)
        self.close()

    def loop(self):
        start = time.monotonic()
        if self.training:
            ctx = mp.get_context('spawn')
            self.stop = ctx.Event()
            self.proc = ctx.Process(target=train, args=(self.a, self.stop))
            self.proc.start()
        else:
            self.policy = plan(self.a)
        try:
            while self.active:
                self.root.update()
                if not self.active:
                    break
                now = time.monotonic()
                if self.training and now - self.last_poll > .20:
                    self.poll()
                    self.last_poll = now
                self.advance(now)
                period = .24 if self.a.ui_check or self.paused or (self.training and not self.actor) else .060
                if now - self.last_draw >= period:
                    self.text()
                    self.draw()
                    self.last_draw = now
                if self.a.ui_check:
                    if now - start > 180:
                        raise TimeoutError('预览自检超时')
                    if not self.training:
                        if self.info['elapsed'] > .1:
                            self.check()
                    elif self.proc.exitcode is not None:
                        self.poll()
                        if self.proc.exitcode:
                            raise RuntimeError('训练子进程失败')
                        if self.generation and self.acted == self.generation:
                            self.text()
                            self.draw()
                            self.check()
                time.sleep(.012)
        except BaseException:
            if self.stop is not None:
                self.stop.set()
            raise


def run(a):
    if a.mode == 'train' and a.run.exists() and any(a.run.iterdir()):
        raise FileExistsError('请为新训练或续训指定空的输出目录')
    if a.require_cad:
        from . import cad, v03
        if not v03.available(a.cad,cad):
            raise FileNotFoundError('未找到私有装配网格')
    root = tk.Tk()
    root.withdraw()
    panel = env = None
    try:
        env = Rescue(**env_options(a), cad_path=a.cad)
        panel = Panel(root, env, a)
        if not a.ui_check:
            root.deiconify()
        panel.loop()
    finally:
        if env is not None:
            env.close()
        root.destroy()
        if panel is not None and panel.proc is not None and panel.proc.pid:
            if panel.proc.is_alive():
                print('预览已关闭，训练进程仍在运行。请保留终端，等待训练保存。', flush=True)
            panel.proc.join()
            if panel.proc.exitcode:
                raise RuntimeError('PPO 训练未成功，请查看终端中的报错。')
