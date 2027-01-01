"""Demo 08. One button start, one immutable match clock and repeated single-item trips."""
import math

from .full_view import POINTS, STOCK, KINDS, validate_full
from .race import Race, STOP, OPEN, FLAT, FRONT, drive, turn
from .trip_zone import delta


class Continuous(Race):
    supports_gate_loop = False
    servos = dict(Race.servos, ESC_OPEN=('gate',OPEN,'ESC_UP'), ESC_UP=('gimbal',FRONT,'ESC_BACK'))
    terminal = ('DONE','TIME','UNCONFIRMED','SPIN_SHOCK','RUSH_NO_VIEW','RUSH_TIMEOUT')
    turning = ('TURN','SPIN','LEAVE','DODGE')
    advancing = ('RUSH','TAKE','CLOSE','RELEASE','PUSH','BYPASS','EXPLORE')
    reverse = ('EXIT','BACK','ESC_BACK')

    def __init__(self,cfg,team,now,yaw,full):
        validate_full(full)
        super().__init__(cfg,team,now,yaw)
        self.full=full
        self.guard=full['danger']
        self.items=full['items']
        self.kind='green'
        self.history=[]
        self.counts={k:0 for k in KINDS}
        self.high={k:0 for k in KINDS}
        self.duration={k:self.items[k]['seconds'] for k in KINDS}
        self.failures={k:0 for k in KINDS}
        self.baseline=None
        self.proof=None
        self.attempt_at=now
        self.last_seen=None
        self.prev_tick=now
        self.alarm=None
        self.clear=0
        self.alerts=0
        self.reason=''
        self.finish_reason=''
        self.direction=1
        self.after_dodge='FIND'
        self.servo_started=False
        self.invalid_since=None
        self.unseen_since=None
        self.backed=False
        self.cleared_once=False
        self.idle_since=None
        self.await_motion=True
        self.arrived=False
        self.travel_cost=0.

    @property
    def score(self):
        return sum(self.counts[k]*POINTS[k] for k in KINDS)

    def report(self,now):
        return dict(points_est=self.score,confirmed=self.counts.copy(),trips=len(self.history),
                    first_ok=bool(self.history),kind=self.kind,remaining_s=round(max(0,180-(now-self.started)),1),
                    risk=self.reason,interventions=self.alerts,finish_reason=self.finish_reason)

    def go(self,state,now,yaw):
        if state=='TIME':
            self.finish_reason='deadline'
        elif state=='UNCONFIRMED':
            self.finish_reason='unconfirmed'
        if state=='RESET_OPEN':
            self.failures[self.kind]+=1
        if state in ('RESET_OPEN','ESC_OPEN','LEAVE','BACK'):
            self.baseline=self.proof=None
            self.released=self.entered=self.arrived=False
            self.target=self.prev=self.push_at=None
        if state=='FIND':
            self.target=self.prev=None
            self.await_empty=True
            self.after_dodge='FIND'
            self.backed=False
        if state=='ESC_BACK':
            self.backed=True
        if state=='LEAVE':
            self.backed=False
        self.unseen_since=None
        if state in ('CARRY','VERIFY'):
            self.proof=None
        self.await_motion=state in ('TURN','SPIN','RUSH','BACK','EXIT','ESC_BACK','BYPASS','EXPLORE')
        self.servo_started=False
        return super().go(state,now,yaw)

    def choose(self,offers,now):
        """Score feasible jobs by expected points per second, preserving first-green priority."""
        ranked=[]
        remaining=180-(now-self.started)
        for kind,x,y,gap in offers:
            if kind not in POINTS or self.high[kind]>=STOCK[kind]:
                continue
            opt=self.items[kind]
            if not opt['enabled'] or (not self.history and kind!='green') or gap<=0:
                continue
            duration=self.duration[kind]+math.hypot(x,y)*self.full['seconds_per_m']
            if duration+self.full['reserve_s']>remaining:
                continue
            alignment=1+abs(math.atan2(y,x))
            risk=1+min(1,self.v['sweep_m']/gap)
            recovery=1+self.failures[kind]/(self.counts[kind]+1)
            value=POINTS[kind]*opt['chance']/(duration*alignment*risk*recovery)
            ranked.append((value,kind,[x,y,gap]))
        return max(ranked,default=None)

    def _blocked(self,f):
        risk=f['safety']
        s=self.state
        if s in self.reverse or s in ('ESC_OPEN','ESC_UP'):
            return False
        if risk['contact']:
            return True
        if s in self.turning:
            return risk['spin']
        if s in self.advancing or s in ('FIND','CARRY','CONFIRM','DOWN','UP'):
            return risk['front'] or risk['spin']
        return False

    def _pause(self,dt):
        # Only freeze local timed movements. The official 180 s deadline never moves.
        self.at+=dt
        if self.push_at is not None:
            self.push_at+=dt
        self.last_cmd=STOP
        self.hits=0
        self.proof=None
        return STOP

    def _divert(self,now,yaw,f):
        s=self.state
        risk=f['safety']
        self.direction=risk['away']
        self.alarm=None
        self.clear=0
        self.reason='divert'
        if s in ('PUSH','VERIFY') and self.released:
            self.released=False
            return self.go('EXIT',now,yaw)
        # Keep a single verified payload for a detour if danger is strictly external.
        keep=(s in ('CARRY','BYPASS','DODGE','RELEASE')
              and (s!='RELEASE' or (not self.servo_started and f['pose']==[FLAT,FRONT])) and f.get('pocket')=='single' and f.get('cargo_kind')==self.kind
              and f.get('entry_clear') and not risk['contact'])
        if s in ('TURN','SPIN','SETTLE','RUSH','LEAVE'):
            self.after_dodge='OPEN' if s!='LEAVE' else 'FIND'
            return self.go('ESC_BACK' if risk['spin'] or risk['contact'] else 'DODGE',now,yaw)
        self.after_dodge='CARRY' if keep else 'FIND'
        if keep:
            self.released=False
            self.baseline=self.proof=None
            return self.go('ESC_BACK' if risk['spin'] else 'DODGE',now,yaw)
        # A blocked opening must never restart the rush after the manoeuvre.
        return self.go('ESC_OPEN',now,yaw)

    def _avoid(self,now,yaw,rate,f,dt,new):
        risk=f['safety']
        if self._blocked(f):
            if self.alarm is None:
                self.alerts+=1
                self.alarm=now
            self.clear=0
            self.reason='near_gate' if risk['contact'] else 'sweep' if risk['spin'] else 'ahead'
            self._pause(dt)
            if not new or now-self.alarm<self.guard['hold_s']:
                return STOP
            if self.state=='DODGE' and (risk['spin'] or risk['contact']):
                if not self.backed:
                    return self.go('ESC_BACK',now,yaw)
                # No unobserved repeated reverse or rotation through a nearby object.
                if now-self.alarm>=15:
                    return self.go('UNCONFIRMED',now,yaw)
                return STOP
            return self._divert(now,yaw,f)
        if self.alarm is not None:
            self.clear+=int(new)
            if self.clear<self.guard['clear_frames'] or now-self.alarm<self.guard['hold_s']:
                self.reason='recheck'
                return self._pause(dt)
            self.alarm=None
            self.clear=0
            self._pause(dt)
            return STOP
        self.reason=''
        return None

    def _pivot(self,now,yaw,rate):
        leaving=self.state=='LEAVE'
        sign=1 if leaving else self.direction
        needed=180 if leaving else self.guard['divert_deg']
        delta_angle=sign*(yaw-self.origin)
        if now-self.at>15:
            return self.go('UNCONFIRMED',now,yaw)
        if delta_angle+max(0,rate*sign)*self.m['brake_s']>=needed-self.m['turn_error_deg']:
            self.braking=True
        if self.braking:
            if abs(rate)>self.m['rest_dps']:
                return STOP
            if leaving:
                return self.go('FIND',now,yaw)
            if self.after_dodge=='CARRY':
                return self.go('BYPASS',now,yaw)
            return self.go(self.after_dodge,now,yaw)
        return turn(sign*self.m['scan_pwm'])

    def step(self,now,yaw,rate,frame,servo_done):
        # The referee's 15 s rule concerns the whole run. Repeated short pauses
        # with no intervening command must not be added back to the clock.
        if (self.state not in self.terminal and self.idle_since is not None
                and now-self.idle_since>=15 and now-self.started<180):
            self.go('UNCONFIRMED',now,yaw)
            self.finish_reason='idle_limit'
            return STOP
        cmd=self._step(now,yaw,rate,frame,servo_done)
        if cmd!=STOP:
            self.idle_since=None
        elif self.idle_since is None:
            self.idle_since=now
        return cmd

    def _step(self,now,yaw,rate,frame,servo_done):
        if self.state in self.terminal:
            return STOP
        if now-self.started>=180:
            return self.go('TIME',now,yaw)
        dt=max(0,now-self.prev_tick)
        self.prev_tick=now
        s=self.state
        stamp=frame.get('stamp') if frame else None
        risk=(frame or {}).get('safety') or {}
        fresh=(type(stamp) in (int,float) and 0<=now-stamp<=self.v['max_age_s']
               and (self.last_seen is None or stamp>=self.last_seen))
        pose=frame.get('pose') if frame else None
        # During a servo transition the reference patches normally disappear.
        # Do not authorize wheels or a new servo with that transient view.
        clearing=s in ('ESC_OPEN','ESC_UP')
        changing=(s in self.servos and not pose and
                  ((self.servo_started and risk.get('transition_ok')) or
                   (clearing and risk.get('raw_valid'))))
        valid=bool(fresh and frame.get('calibrated') and
                   ((risk.get('valid') and pose and risk.get('away') in (-1,1)
                     and all(type(risk.get(k)) is bool for k in ('front','spin','contact')))
                    or changing))
        if s in ('TURN','RUSH','SETTLE','SPIN') and pose!=[FLAT,FRONT]:
            valid=False
        if s in ('EXIT','BACK','EXPLORE') and (not pose or pose[1]!=FRONT):
            valid=False
        if not valid:
            self.reason='missing_view'
            if self.invalid_since is None:
                self.invalid_since=now
            if (fresh and s in self.servos and self.servo_started and not pose
                    and risk.get('raw_valid') and not risk.get('transition_ok') and not clearing):
                self.alerts+=1
                self.after_dodge='FIND'
                return self.go('ESC_OPEN',now,yaw)
            if now-self.invalid_since>=15:
                return self.go('UNCONFIRMED',now,yaw)
            if self.alarm is not None:
                self.clear=0
            return self._pause(dt)
        self.invalid_since=None
        new=self.last_seen is None or stamp>self.last_seen
        self.last_seen=stamp
        if not changing:
            opponent='blue' if self.team=='red' else 'red'
            away=risk.get('zones',{}).get(opponent)
            if away and not risk['front']:
                risk=dict(risk,front=True,away=away)
                frame=dict(frame,safety=risk)
            response=self._avoid(now,yaw,rate,frame,dt,new)
            if response is not None:
                return response
        if self.await_motion:
            if stamp<self.at:
                return STOP
            self.at=now
            self.await_motion=False
        if s in ('DODGE','LEAVE','ESC_BACK','BYPASS','EXPLORE'):
            if s in ('DODGE','LEAVE') and stamp<self.at:
                return STOP
            if pose[1]!=FRONT or (self.after_dodge=='CARRY' and s!='LEAVE' and
                (frame.get('cargo_kind')!=self.kind or frame['pocket']!='single'
                 or not frame.get('entry_clear') or not frame.get('cargo_xy')
                 or not self.target or math.dist(self.target,frame['cargo_xy'])>self.v['track_m'])):
                return self.go('RESET_OPEN',now,yaw)
            if s in ('DODGE','LEAVE'):
                return self._pivot(now,yaw,rate)
            if s=='ESC_BACK':
                if now-self.at<self.guard['retreat_s']:
                    return drive(-20)
                self.alarm=now
                self.clear=0
                return self.go('DODGE',now,yaw)
            if (now-self.at>=self.full['reposition_s'] or not frame.get('lane_clear')
                    or (s=='EXPLORE' and frame['pocket']!='empty')):
                return self.go('CARRY' if s=='BYPASS' else 'FIND',now,yaw)
            return drive(20)
        if s in self.servos:
            if not self.servo_started and s in ('CLOSE','RELEASE'):
                if stamp<self.at:
                    return STOP
                required=self.poses['TAKE' if s=='CLOSE' else 'CARRY']
                if (pose!=required or frame.get('cargo_kind')!=self.kind or frame['pocket']!='single'
                        or not frame.get('entry_clear') or not frame.get('cargo_xy')
                        or not self.target or math.dist(self.target,frame['cargo_xy'])>self.v['track_m']):
                    return self.go('RESET_OPEN',now,yaw)
                if s=='RELEASE':
                    z=frame.get('banks',{}).get(self.team,{}).get(self.kind)
                    if not self._aligned(z) or not self._same(z,self.baseline):
                        self.released=False
                        return self.go('CARRY',now,yaw)
            cmd=super().step(now,yaw,rate,frame,servo_done)
            if cmd[0]=='servo':
                self.servo_started=True
            return cmd
        if s in self.poses:
            zone=frame.get('banks',{}).get(self.team,{}).get(self.kind)
            frame=dict(frame,zones={self.team:zone} if zone else {})
        if s=='FIND' and not self.await_empty:
            costs=[self.duration[k] for k in KINDS if self.items[k]['enabled']
                   and self.high[k]<STOCK[k] and (k=='green' or self.history)]
            if not costs or 180-(now-self.started)<min(costs)+self.full['reserve_s']:
                self.finish_reason='enabled_stock' if not costs else 'budget'
                return self.go('DONE',now,yaw)
        return super().step(now,yaw,rate,frame,servo_done)

    def _aligned(self,z):
        return (z and not z['ambiguous'] and not z['blocked'] and z['level']
                and abs(z['dx'])<=self.z['align_px'] and z['lip_y']>=self.z['release_y'])

    def _same(self,z,old):
        return (old and old['counts']==z['counts'] and all(
            len(old['positions'][k])==len(z['positions'][k]) and
            all(abs(a-b)<=self.full['position_tol']
                for a,b in zip(old['positions'][k],z['positions'][k])) for k in KINDS))

    def _proof(self,z):
        # Count distinct new frames with the SAME baseline/candidate set.
        if self.proof is not None and not self._same(z,self.proof):
            self.hits=0
            self.proof=None
        if self.proof is None:
            self.proof=z
        return self.stable(True)

    def _delivery(self,now,yaw,f):
        z=f['zones'].get(self.team)
        if self.state=='CARRY':
            pos=f.get('cargo_xy')
            if (f['pocket']!='single' or not f.get('entry_clear') or not pos
                    or not self.target or math.dist(pos,self.target)>self.v['track_m']):
                return self.go('RESET_OPEN',now,yaw)
            self.target=tuple(pos)
            # slot_px is measured at the release line. A smaller distant panel
            # must not force an endless retreat before it can be seen clearly.
            far=z and z['lip_y']<self.z['release_y']
            if z and (z.get('obstacle') or (z['blocked'] and not z.get('crowded'))
                      or (not far and (not z['level'] or z['blocked'] or z['ambiguous']
                      or any(z['counts'][k]<self.high[k] for k in KINDS)))):
                self.hits=0
                self.proof=None
                if self.unseen_since is None:
                    self.unseen_since=now
                if now-self.unseen_since>=self.full['review_s']:
                    self.direction=-1 if z['dx']<0 else 1
                    self.after_dodge='CARRY'
                    return self.go('ESC_BACK',now,yaw)
                return STOP
            self.unseen_since=None
            if not self._aligned(z):
                self.hits=0
                self.proof=None
                if not z:
                    if abs(yaw-self.origin)>=360 and f.get('lane_clear'):
                        self.after_dodge='CARRY'
                        return self.go('BYPASS',now,yaw)
                    return turn(self.m['scan_pwm'])
                if abs(z['dx'])>self.z['align_px']:
                    return turn(self.m['scan_pwm'] if z['dx']<0 else -self.m['scan_pwm'])
                if z['lip_y']<self.z['release_y']:
                    return drive(self.m['carry_pwm'])
                return STOP
            if self._proof(z):
                self.baseline=z
                self.released=True
                return self.go('RELEASE',now,yaw)
            return STOP
        if self.state=='PUSH':
            if not z or not z['level'] or not self.baseline:
                self.released=False
                return self.go('EXIT',now,yaw)
            # Freeze the original slot at release, rather than chasing the next gap.
            if (f['pocket']=='empty' and f['entry_clear'] and
                    delta(self.baseline,z,self.kind,self.full['position_tol'])):
                self.arrived=True
                return self.go('EXIT',now,yaw)
            lo,hi=self.baseline['slot']
            crossing=z.get('crossing') and f['pocket']=='empty'
            carrying=(f['pocket'] in ('single','entering') and f.get('cargo_kind')==self.kind)
            if (not f['entry_clear'] or not (carrying or crossing)
                    or not self._same(z,self.baseline) or not lo<z['axis']<hi
                    or abs(z['dx'])>self.z['align_px']
                    or ((z['blocked'] or z['ambiguous']) and not crossing)):
                self.released=False
                return self.go('EXIT',now,yaw)
            if self.push_at is None:
                self.push_at=now
            return drive(20)
        good=(self.released and (self.arrived or self.push_at is not None) and f['pocket']=='empty'
              and f['entry_clear'] and delta(self.baseline,z,self.kind,self.full['position_tol']))
        if good and self._proof(z):
            self.counts[self.kind]+=1
            for k in KINDS:
                self.high[k]=max(self.high[k],z['counts'][k])
            cost=now-self.attempt_at-self.travel_cost
            self.history.append(dict(kind=self.kind,points=POINTS[self.kind],team=self.team,
                                     finish=round(now-self.started,2),counts=z['counts'].copy()))
            self.duration[self.kind]=max(self.items[self.kind]['seconds'],
                                         (self.duration[self.kind]+cost)/2)
            self.failures[self.kind]=0
            self.after_dodge='FIND'
            if all(self.high[k]>=STOCK[k] or not self.items[k]['enabled'] for k in KINDS):
                self.finish_reason=('observed_stock' if all(self.high[k]>=STOCK[k] for k in KINDS)
                                    else 'enabled_stock')
                return self.go('DONE',now,yaw)
            return self.go('LEAVE',now,yaw)
        if not good:
            self.hits=0
            self.proof=None
        if now-self.at>=self.full['review_s']:
            # No invented score or unlock. Seek another legal object, don't wait 15 seconds.
            self.failures[self.kind]+=1
            if f['pocket']!='empty':
                return self.go('RESET_OPEN',now,yaw)
            self.after_dodge='FIND'
            return self.go('LEAVE',now,yaw)
        return STOP

    def visual(self,now,yaw,f):
        if self.state=='FIND':
            if self.await_empty:
                empty=f['pocket']=='empty' and f['entry_clear']
                if not empty and now-self.at>=self.full['review_s'] and not self.cleared_once:
                    # One extra withdrawal to clear a residual after scattering.
                    self.cleared_once=True
                    self.after_dodge='FIND'
                    self.direction=f['safety']['away']
                    return self.go('ESC_BACK',now,yaw)
                out=super().visual(now,yaw,dict(f,targets=[]))
                if not self.await_empty:
                    self.cleared_once=False
                return out
            # Keep a previously selected, still feasible object during approach.
            # A new score ranking is useful after a loss, not at every noisy frame.
            matching=[p for p in f['offers'] if self.prev and p[0]==self.kind
                      and math.dist(p[1:3],self.prev)<=self.v['track_m']]
            choice=self.choose(matching,now) if len(matching)==1 else None
            if not choice:
                choice=self.choose(f['offers'],now)
            if choice:
                _,kind,pt=choice
                if self.kind!=kind or self.prev is None:
                    self.attempt_at=now
                    self.travel_cost=math.hypot(*pt[:2])*self.full['seconds_per_m']
                    self.hits=0
                self.kind=kind
                f=dict(f,targets=[pt])
            else:
                if (abs(yaw-self.origin)>=360 and f.get('lane_clear')
                        and f['pocket']=='empty' and f['entry_clear']):
                    return self.go('EXPLORE',now,yaw)
                f=dict(f,targets=[])
        elif self.state=='TAKE':
            f=dict(f,targets=[p[1:] for p in f['offers'] if p[0]==self.kind])
        if self.state in ('TAKE','CONFIRM','CARRY') and f['pocket'] in ('entering','single'):
            if f.get('cargo_kind')!=self.kind:
                return self.go('RESET_OPEN',now,yaw)
        if self.state in ('CARRY','PUSH','VERIFY'):
            return self._delivery(now,yaw,f)
        return super().visual(now,yaw,f)
