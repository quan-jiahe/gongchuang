"""B3 conservative *shadow* policy, no actuator API and no physical output.
Every row is an independent camera observation with optional verified evidence.
The field oracle, competition scoreboard and training rewards are NOT inputs.
"""
from dataclasses import dataclass,asdict
from math import isfinite
from wire import report

def load_ok(load,first):
    return load=='G' if first else (load=='O' or (1<=len(load)<=3 and not set(load)-set('GB')))

def zone_for(load):return 5 if load=='O' else 4

@dataclass(frozen=True)
class Decision:
    ms:int
    phase:str
    request:int
    why:str
    intent:str
    first:bool
    confirmed:int
    estimate:int
    outputs:tuple=(0,0,0)
    def dict(self):return asdict(self)

def valid_proof(proof,bag,team,trip,seq):
    """Requires independent calibrated track evidence, never inferred from InBox disappearing."""
    if not isinstance(proof,dict):return False
    # A bounding box must be wholly inside the measured interior, beyond the inner edge.
    if (proof.get('team')!=team or proof.get('trip')!=trip or proof.get('seq')!=seq
        or proof.get('side')!=zone_for(bag) or proof.get('source') not in ('fixture','reviewed')
        or proof.get('crossed') is not True or proof.get('stable') is not True
        or proof.get('released') is not True or proof.get('occluded') is not False
        or proof.get('bounce') is not False or proof.get('on_fence') is not False):return False
    def box(b):return isinstance(b,list) and len(b)==4 and all(type(x) in (int,float) and isfinite(x) for x in b) and b[0]<b[2] and b[1]<b[3]
    area=proof.get('interior')
    if not box(area):return False
    rows=proof.get('items')
    if not isinstance(rows,list) or len(rows)!=len(bag):return False
    kinds='';ids=[]
    for it in rows:
        if not isinstance(it,dict) or not box(it.get('box')):return False
        x,y,X,Y=it['box']
        if not (area[0]<x and area[1]<y and X<area[2] and Y<area[3]):return False
        if type(it.get('id'))!=str or not it['id'] or it.get('kind') not in ('G','B','O'):return False
        ids.append(it['id']);kinds+=it['kind']
    return len(set(ids))==len(bag) and sorted(kinds)==sorted(bag)

class Match:
    def __init__(self,team,spawn,*,deadband=None,stop=None,lip=None,fixture=False,exit_limit=None):
        if team not in (1,2) or spawn not in range(1,5):raise ValueError('抽签队色或出发区无效')
        self.team,self.spawn=team,spawn
        self.options=(deadband,stop,lip); self.fixture=fixture;self.exit_limit=exit_limit
        self.now=0;self.start=self.last=self.seq=self.captured=None
        self.idle=self.contact=None;self.reason='';self.phase='WAIT';self.first=True
        self.bag='';self.candidate='';self.count=0;self.locked_ids=None
        self.seen=set();self.confirmed=self.estimate=0;self.epoch=0;self.entered=0
        self.left=False;self.confirmations=[];self.ready=False
    def mode(self):
        return 3 if self.bag else (1 if self.first else 2)
    def emit(self,why,intent='HOLD'):
        return Decision(self.now,self.phase,self.mode(),self.reason or why,intent,self.first,self.confirmed,self.estimate)
    def transition(self,phase):
        if self.phase!=phase:self.phase=phase;self.entered=self.now
    def stop(self,why):
        if not self.reason:self.reason=why
        self.transition('LOCK');return self.emit(self.reason)
    def tick(self,t):
        if self.reason:return self.emit(self.reason)
        if type(t)!=int or t<self.now:return self.stop('clock_invalid')
        self.now=t
        if self.start is None:return self.emit('waiting_for_start')
        if t-self.start>=180000:return self.stop('time_180s')
        if self.contact is not None and t-self.contact>10000:return self.stop('separation_required_timer_not_reset')
        if self.idle is not None and t-self.idle>=15000:return self.stop('stationary_15s')
        if self.exit_limit and not self.left and t-self.start>=self.exit_limit:return self.stop('exit_deadline')
        if self.last is not None and t-self.last>=160:return self.stop('link_timeout')
        if self.captured is not None and t-self.captured>=200:return self.stop('frame_expired')
        return self.emit('waiting')
    def accept(self,row):
        try:return self._accept(row)
        except (TypeError,ValueError,KeyError,IndexError,OverflowError,AttributeError):return self.stop('invalid_input')
    def _accept(self,f):
        if self.reason:return self.emit(self.reason)
        if not isinstance(f,dict):return self.stop('non_record')
        self.tick(f['ms'])
        if self.reason:return self.emit(self.reason)
        if f.get('estop') is not False:return self.stop('estop_or_unknown')
        if f.get('start') is True:
            if self.start is not None:return self.stop('second_start')
            self.start=self.now;self.transition('SEARCH')
        if self.start is None:return self.emit('waiting_for_start')
        if f.get('team')!=self.team or f.get('spawn')!=self.spawn:return self.stop('draw_changed')
        if f.get('mode')!=self.mode():return self.stop('stale_mode')
        seq=f['seq'];cap=f['capture_ms']
        if type(seq)!=int or not 0<=seq<=65535 or (self.seq is not None and (seq-self.seq)%65536!=1):return self.stop('sequence_gap')
        if type(cap)!=int or cap<self.start or not 0<=self.now-cap<200 or (self.captured is not None and cap<=self.captured):return self.stop('stale_frame')
        if self.last is not None and self.now<=self.last:return self.stop('duplicate_time')
        _,r=report(bytes.fromhex(f['hex']),self.mode())
        self.last,self.seq,self.captured=self.now,seq,cap
        if r.danger:return self.stop('danger')
        if f.get('unsafe'):return self.stop('unsafe_'+str(f['unsafe']))
        if self.phase=='VERIFY' and self.now-self.entered>=1800:return self.stop('delivery_uncertain')
        if f.get('contact') is True:
            self.contact=self.now if self.contact is None else self.contact
            self.confirmations.clear();self.count=0;return self.emit('yield_contact')
        self.contact=None
        # Clearance and motion are external evidence, not present in legacy UART.
        if not all(f.get(k) is False for k in ('edge','enemy_zone','opponent','contact')) or f.get('safe') is not True:
            self.confirmations.clear();self.count=0;return self.emit('clearance_not_verified')
        if f.get('moving') is False:
            self.idle=self.now if self.idle is None else self.idle
        elif f.get('moving') is True:self.idle=None
        else:
            self.confirmations.clear();self.count=0
            return self.emit('motion_unknown')
        self.left |= f.get('left_start') is True
        db,stop,lip=self.options
        if any(type(q) not in (int,float) or not isfinite(q) for q in (db,stop,lip)) or not (0<db<=150 and 60<=stop<=470 and 0<lip<=480):
            return self.emit('uncalibrated')
        bag=f.get('load')
        if type(bag)!=str or set(bag)-set('GBO') or r.in_box!=len(bag) or f.get('confident') is not True:
            return self.stop('unknown_load')
        bag=''.join(sorted(bag))
        if bag and not load_ok(bag,self.first):return self.stop('first_single_green' if self.first else 'illegal_mix')
        if self.bag:
            if bag and bag!=self.bag:return self.stop('load_changed')
            if r.target not in (0,zone_for(self.bag)):return self.stop('wrong_half')
            if self.phase=='VERIFY':
                p=f.get('proof')
                valid=(not bag and valid_proof(p,self.bag,self.team,self.epoch,seq)
                       and (self.fixture or p['source']=='reviewed'))
                ids=tuple(sorted((it['id'],it['kind']) for it in p['items'])) if valid else None
                if not valid or ids!=self.locked_ids or any(x[0] in self.seen for x in ids):
                    self.confirmations.clear()
                    if self.now-self.entered>=1800:return self.stop('delivery_uncertain')
                    return self.emit('no_delivery_evidence')
                self.confirmations.append(self.now)
                if len(self.confirmations)>=4 and self.now-self.confirmations[0]>=250:
                    self.seen.update(x[0] for x in ids)
                    self.confirmed+=len(self.bag);self.estimate+=sum(dict(G=5,B=10,O=15)[k] for k in self.bag)
                    self.first=False;self.bag='';self.candidate='';self.count=0;self.locked_ids=None
                    self.confirmations.clear();self.transition('SEARCH');return self.emit('confirmed')
                return self.emit('checking_complete_entry')
            if not bag:return self.stop('lost_before_lip')
            if self.now-self.entered>=5000:return self.stop('stage_timeout')
            if not r.target:return self.emit('zone_not_visible')
            if abs(r.x_error)>db:return self.emit('line_up_zone','ALIGN_R' if r.x_error>0 else 'ALIGN_L')
            if r.y_pos>=lip:
                self.transition('VERIFY');self.confirmations.clear();return self.emit('verify_not_scored')
            return self.emit('correct_zone','GROUND_PUSH')
        if not r.target:
            was=self.phase=='APPROACH';self.count=0;self.candidate=''
            if was:return self.stop('target_lost')
            return self.emit('no_target')
        k={1:'G',2:'B',3:'O'}[r.target]
        if self.first and k!='G':return self.stop('first_target_not_green')
        if bag and k not in bag:return self.stop('identity_mismatch')
        if self.candidate!=k:self.count=0
        self.candidate=k;self.count+=1
        if self.count<3:return self.emit('debounce')
        self.transition('APPROACH')
        if self.now-self.entered>=5000:return self.stop('approach_timeout')
        if bag:
            ids=f.get('ids')
            if (not isinstance(ids,list) or len(ids)!=len(bag)
                or any(type(z)!=str or not z or z in self.seen for z in ids) or len(set(ids))!=len(ids)):
                return self.emit('identity_unverified')
            self.locked_ids=tuple(sorted(zip(ids,f['load'])));self.bag=bag;self.epoch+=1;self.transition('ZONE')
            return self.emit('payload_locked')
        if r.y_pos>=stop:return self.emit('stop_distance')
        if abs(r.x_error)>db:return self.emit('center','ALIGN_R' if r.x_error>0 else 'ALIGN_L')
        return self.emit('single_lane','APPROACH')
