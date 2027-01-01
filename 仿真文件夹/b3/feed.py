"""Read-only preview data. Training and preview never share a simulator or a model."""
from collections import deque
from io import BytesIO
import json
import os
from pathlib import Path
import time

import numpy as np


def publish(path, content):
    """Keep a complete previous generation readable until replacement succeeds."""
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_bytes(content)
    for attempt in range(12):
        try:
            os.replace(temp, path)
            return
        except PermissionError:  # Windows can briefly lock a file being read
            if attempt == 11:
                raise
            time.sleep(.01)


class Actor:
    """Deterministic SB3 MlpPolicy action mean; no pickle or torch in the UI."""
    def __init__(self, data):
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            self.step = int(archive['step'])
            self.weights = tuple(archive[f'w{i}'] for i in range(6))
        if tuple(x.shape for x in self.weights) != ((128,117), (128,), (128,128), (128,), (3,128), (3,)):
            raise ValueError('策略网络不是本项目的 117→128→128→3 结构')

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        for i in range(0, 6, 2):
            x = np.einsum('ij,...j->...i', self.weights[i], x) + self.weights[i+1]
            if i != 4:
                x = np.tanh(x)
        return x.clip(-1., 1.)


def actor_bytes(model):
    policy = model.policy
    weights = [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]
    buf = BytesIO()
    np.savez(buf, step=model.num_timesteps,
             **{f'w{i}': w.detach().cpu().numpy() for i, w in enumerate(weights)})
    data = buf.getvalue()
    # A changed architecture or preprocessing must never show an unrelated action.
    obs = model._last_obs
    with np.errstate(all='raise'):
        expected, _ = model.predict(obs, deterministic=True)
        if not np.allclose(Actor(data)(obs), expected, rtol=2e-4, atol=2e-5):
            raise RuntimeError('预览动作与 PPO 不一致，拒绝发送错误策略')
    return data


def training_monitor(model, args, stop):
    from stable_baselines3.common.callbacks import BaseCallback
    import torch

    class Monitor(BaseCallback):
        def __init__(self):
            super().__init__()
            self.started = time.monotonic()
            self.initial = model.num_timesteps
            self.version = model._n_updates
            self.recent = deque(maxlen=20)
            self.episodes = self.last_emit = 0
            device = next(model.policy.parameters()).device
            if args.device == 'cuda' and device.type != 'cuda':
                raise RuntimeError('请求 CUDA，但 PPO 参数未上显卡，已停止。')
            self.device = device
            name = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
            self.status = dict(step=self.initial, total=self.initial + args.steps,
                               device=str(device), name=name, optimizer='',
                               version=0, phase='running', episodes=0)
            print(f'[B3] PPO 参数：{device} | {name} | MuJoCo 物理：CPU', flush=True)

        def emit(self, phase):
            n = model.num_timesteps
            info = self.status
            info.update(step=n, phase=phase, episodes=self.episodes,
                        fps=round((n - self.initial) / max(.001, time.monotonic() - self.started), 1))
            if self.recent:
                info.update(score=float(np.mean([v[0] for v in self.recent])),
                            reward=float(np.mean([v[1] for v in self.recent])))
            self.last_emit = n
            publish(args.run / 'progress.json', json.dumps(info, ensure_ascii=False).encode('utf-8'))

        def after_update(self):
            if model._n_updates == self.version:
                return
            # Adam creates these tensors lazily, only after a real gradient update.
            states = [s['exp_avg'] for s in model.policy.optimizer.state.values() if 'exp_avg' in s]
            if not states or any(t.device != self.device for t in states):
                raise RuntimeError('未在指定设备上确认 Adam 优化器的更新张量')
            if not self.status['optimizer']:
                print(f'[B3] 已核验 Adam 更新张量：{states[0].device}，共 {len(states)} 个', flush=True)
            data = actor_bytes(model)
            publish(args.run / 'actor.npz', data)
            self.status.update(version=model.num_timesteps, optimizer=str(states[0].device))
            self.version = model._n_updates
            self.emit('running')

        def _on_rollout_start(self):
            # In SB3 this callback follows the preceding rollout's optimizer pass.
            self.after_update()
            self.emit('running')

        def _on_step(self):
            for info in self.locals['infos']:
                if 'episode' in info:
                    ep = info['episode']
                    self.recent.append((ep['score'], ep['r']))
                    self.episodes += 1
            if model.num_timesteps - self.last_emit >= 64:
                self.emit('running')
            return not stop.is_set()

        def _on_training_end(self):
            self.after_update()

    return Monitor()
