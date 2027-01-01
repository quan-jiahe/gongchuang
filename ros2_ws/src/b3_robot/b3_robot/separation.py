"""Short visual-servo steps for a two-green separation, in vehicle coordinates."""
from .race import STOP, drive, turn


PARAMS = {
    'split_pwm': (24,20,30), 'fork_s': (.12,.06,.20), 'fork_deg': (7,3,12),
    'wedge_s': (.12,.06,.20), 'seam_px': (12,6,20), 'split_steps': (7,3,12)
}


class Separation:
    def __init__(self):
        self.last = None
        self.count = self.steps = 0
        self.active = False
        self.relook = False
        self.retreated = False
        self.missing = None

    def observe(self, q, f, now, yaw, fresh):
        """Consume pair observations before ordinary pickup vetoes. None resumes pickup."""
        wedge = q.state=='WEDGE'
        p = f.get('guidance') or {}
        kind = p.get('mode')
        cfg = q.cfg
        block = f.get('tool_block')
        if f.get('pose')!=('down' if wedge else 'open'):
            block = 'CHECK_POSE'
        if self.active:
            # Never follow a stale seam past the end of a stroke.
            if (not block and now<q.until and abs(yaw-self.start_yaw)<cfg['fork_deg']
                    and kind!='APART' and not f.get('apart') and f.get('pocket')!='SINGLE'):
                return q.motor
            self.active = False
            if self.last[0].startswith('FORK_'):
                self.relook = True
            self.last = None
            return q.rest(now)
        if not wedge and not kind and not f.get('layout'):
            self.last = None
            return None
        if q.motor!=STOP:
            return q.rest(now)
        if not fresh or f['stamp']<q.after:
            return STOP
        q.target = q.lost = None
        q.good = 0
        action = None
        sign = 0
        if not block:
            if wedge:
                if kind=='APART':
                    action = 'APART'
                elif kind=='V':
                    dx = p['dx']
                    if abs(dx)>cfg['seam_px']:
                        action,sign = 'V_ALIGN',1 if dx<0 else -1
                    else:
                        action = 'V_PUSH' if p['at_edge'] else 'V_APPROACH'
                elif f.get('layout')=='V' and f['bottom']<205:
                    # Distant boxes can guide approach, but never the contact stroke.
                    dx = f['cx']-287
                    action = 'V_ADVANCE'
                    if abs(dx)>cfg['seam_px']:
                        action,sign = 'V_ALIGN',1 if dx<0 else -1
            elif kind=='V' or f.get('layout')=='V':
                if (f.get('pocket')=='EMPTY' and not f.get('locked') and
                        not p.get('reposition') and (kind=='V' or f['bottom']<220)):
                    action = 'V_LOWER'
                else:
                    action = 'V_CLEAR'
            elif kind=='FORK':
                side = p['fork']
                sign = -1 if side=='left' else 1
                action = 'FORK_'+side.upper()
                if p['aim'][1]<p['tip'][1]-25 and not p['overlap']:
                    action,sign = 'FORK_ADVANCE',0
            elif f.get('layout')=='FORK' and f['bottom']<330:
                dx = f['dx']
                if abs(dx)>55:
                    action,sign = 'PAIR_ALIGN',1 if dx<0 else -1
                else:
                    action = 'PAIR_ADVANCE'
        if action is None:
            self.last = None
            q.note = block or 'FIND_SEAM'
            if self.missing is None:
                self.missing = now
            if wedge and now-self.missing>.8:
                self.relook = True
                return q.enter('V_OPEN',now)
            return STOP
        self.missing = None
        key = (action,sign)
        self.count = self.count+1 if self.last==key else 1
        self.last = key
        if self.count<3:
            q.note = 'CHECK_'+action
            return STOP
        self.last = None
        q.note = action
        if action=='APART':
            self.relook = True
            return q.enter('V_OPEN',now)
        if self.steps>=cfg['split_steps']:
            # Reacquire from a wider view once. Do not keep reversing into unseen space.
            q.note = 'SPLIT_REASSESS'
            if wedge:
                self.relook = True
                return q.enter('V_OPEN',now)
            if f.get('pocket')=='EMPTY' and not f.get('locked') and not p.get('reposition'):
                return q.enter('FLAT',now)
            return STOP
        if action=='V_LOWER':
            return q.enter('V_LOWER',now)
        if action=='V_CLEAR':
            if self.retreated or q.travel<.06:
                q.note = 'V_TOO_CLOSE'
                return STOP
            return q.recover(now,'V_CLEAR')
        self.steps += 1
        self.active = True
        self.last = key
        self.start_yaw = yaw
        if sign:
            seconds = cfg['fork_s'] if kind=='FORK' else min(.10,cfg['turn_s'])
            return q.pulse(now,turn(sign*cfg['turn_pwm']),seconds,action)
        return q.pulse(now,drive(cfg['split_pwm']),cfg['wedge_s'] if wedge else cfg['near_s'],action)

