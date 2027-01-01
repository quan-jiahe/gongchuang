'use strict';
const q=s=>document.querySelector(s), qa=s=>[...document.querySelectorAll(s)];
const token=q('meta[name=b3-token]').content;
const n=(x,d=0)=>(x===null||x===undefined)?'—':Number(x).toFixed(d);
let state=null,stateAt=0,gesture=null,prevFrame=null,stopping=false;
const signed=x=>x==null?'—':(x>0?'+':'')+x;
const controls='[data-drive],[data-wheel],[data-jog],[data-center],[data-servo],[data-delta]';
function clearGesture(){
  if(!gesture)return;
  clearTimeout(gesture.timer);
  gesture.button.classList.remove('held');
  gesture=null;
}
function message(text,error=false){
  const local=gesture?.button.closest('.servo-part')?.querySelector('.feedback');
  if(local){local.textContent=text;local.classList.toggle('err',error);}
  const e=q('#notice');e.textContent=text;e.classList.toggle('err',error);
}
async function post(path,data={},end=false){
  const r=await fetch('/api/'+path,{
    method:'POST',headers:{'Content-Type':'application/json','X-B3-CSRF':token},
    body:JSON.stringify(data),keepalive:end,cache:'no-store'});
  const read=await r.json();if(!r.ok)throw Error(read.error||'请求失败');return read;
}
async function stop(explain=true){
  if(gesture?.role&&explain)message('已请求停机');
  clearGesture();
  if(stopping)return;
  stopping=true;
  try{
    const d=await post('stop',{},true);
    if(explain)message(d.text);
  }catch(e){message(e.message+'。停机未确认，请切断动力。',true);}
  finally{stopping=false;}
}
function render(d){
  state=d;stateAt=performance.now();
  q('#mode').textContent=d.demo?'演示 · 模拟数据':d.control?'台架控制':'只读 / 离线';
  q('#mode').classList.toggle('ok',d.demo);
  const links={ready:'通讯正常',timeout:'通讯超时',recovering:'恢复中',mismatch:'固件不匹配',no_handshake:'未完成握手'};
  q('#link').textContent=!d.up&&d.msg.startsWith('未打开 UART')?d.msg:(links[d.link_state]||'未完成握手');
  q('#link').title=d.msg+(d.aux_msg?' | 辅助：'+d.aux_msg:'');
  q('#link').classList.toggle('ok',d.up);q('#link').classList.toggle('off',!d.up);
  const a=d.serial_stats;
  q('#version').textContent='上位机 '+d.app_revision+' · 固件 '+(d.fw||'—')+(!d.up&&d.fw?'（上次确认）':'')
    +' · 通讯龄 '+(d.age==null?'—':d.age+' ms')+(a.aux_fail?' · 辅助缺包 '+a.aux_fail:'');
  const counts=q('#link-counts');
  counts.textContent='本次会话 · 主状态成功 '+a.status_ok+' · 补读成功 '+a.retry_ok+'/'+a.status_retry
    +' · 主状态失败 '+a.status_fail+' · 握手恢复 '+a.recovery+' · 时钟跳变 '+a.clock_discontinuity;
  counts.classList.toggle('warn',!!(a.status_retry||a.status_fail||a.info_fail||a.clock_discontinuity||a.control_fail||a.sample_expired));
  counts.title=d.link_events.map(e=>new Date(e.unix_s*1000).toLocaleTimeString()+' '+e.source+' '+e.detail).join('\n');
  const m=d.mcu, fresh=d.up&&d.mcu_age_ms!==null&&d.mcu_age_ms<1200;
  const sw=d.sw1_down==null?'—':d.sw1_down?'按下':'松开';
  q('#uart-detail').textContent=(a.device?a.device+' · ':'')+'SW1 (PD3) 采样：'+sw
    +' · 往返 '+n(a.last_rtt_ms,1)+' ms · 无字节超时 '+(a.silent_timeout||0)
    +' · 坏帧 '+(a.bad_frame||0)+' · 迟到/错序 '+(a.stale_seq||0)
    +(m?' · 板端'+(fresh?'':'上次')+' ORE '+m.overrun+' / 线路错误 '+m.line_error+' / 缓冲溢出 '+m.rx_drop+' / 拒帧 '+m.rejected:'')
    +(!d.up?' · '+d.msg:'');
  if(gesture&&(!d.up||d.sw1_down)){
    message(d.sw1_down?'SW1 已停机，松开后需重新操作。':'通讯中断，已取消动作。',true);
    stop(false);
  }
  const ready=d.control&&d.up&&!d.sw1_down&&!stopping&&!gesture&&[0,4,5].includes(d.phase);
  q('#phase').textContent=d.phase_label;
  q('#phase').classList.toggle('ok',d.phase===2);
  q('#sim-key').hidden=!d.demo;
  q('#sim-key').textContent=d.sim_key?'模拟 SW1：已按下 · 点击松开':'模拟 SW1：已松开 · 点击停机';
  q('#sim-key').classList.toggle('safe',d.sim_key);
  q('.vision').hidden=d.camera_label==='未开启摄像头';
  q('#video-meta').textContent=d.camera_label;
  q('#video-age').textContent='采样龄 '+(d.camera_age==null?'—':d.camera_age+' ms');
  q('#gyro-age').textContent=d.gyro?'采样龄 '+d.gyro_age+' ms':d.demo?'—':'未读到有效样本';
  ['x','y','z'].forEach((x,i)=>q('#g'+x).textContent=n(d.gyro?.[i],3));
  for(let i=0;i<2;i++){
    q('#raw'+i).textContent=n(d.raw[i]);q('#rate'+i).textContent=n(d.rate[i],1);
    q('#rpm'+i).textContent=n(d.rpm[i],1);
    q('#delta'+i).textContent=signed((d.action_delta||d.last?.delta)?.[i]);
    const side=i?'right':'left', trial=d.encoder_trials[side],cfg=d.sensors.encoder[side];
    const configured=cfg.forward_count_sign;
    q('#trial'+i).textContent=(i?'右':'左')+'轮 · 前进 Δ '+signed(trial.forward)+' / 后退 Δ '+signed(trial.reverse)
      +' · '+(trial.note||'待双向试转')+' · 配置 '+signed(configured)
      +(configured&&trial.sign&&configured!==trial.sign?'（与实测不符）':'');

  }
  const verified=d.sensors.driver_verified===true;
  const enc=d.sensors.encoder;
  q('#pwm-note').textContent='现场起转 '+d.start_pwm+'% · 前进 PH 左 '+signed(enc.left.forward_ph_sign)+' / 右 '+signed(enc.right.forward_ph_sign);
  q('#enc-note').textContent=verified?'建议值仅供核对，不自动写入。每圈计数和方向均标定后显示 RPM。':'驱动未核线：轮控锁定（driver_verified）。';
  for(const role of ['gate','gimbal']){
    const s=d.sensors.servo[role], e=q('#'+role), c=d.servo_cmd[role];
    const ref=d.servo_refs[role], p=s.points_deg_us;
    e.querySelector('.servo-config').textContent=s.channel.toUpperCase()+' · '+s.scale+' '+p[0][0]+'…'+p.at(-1)[0]+'° / '+p[0][1]+'…'+p.at(-1)[1]+' µs';
    e.querySelector('.servo-set').textContent=c?c.angle+'° / '+c.pulse+' µs':'—';
    e.querySelector('.ref').textContent=!ref?'等待板端参考脉宽':ref.angle==null?'参考超出校准表，断动力核对':
      ref.us?'板端指令参考 '+ref.angle+'° / '+ref.us+' µs':'尚无指令，首次将从 1500 µs 起步，请卸臂';
    e.querySelector('[data-center]').disabled=!ready||ref?.angle==null;
    e.querySelectorAll('[data-servo],[data-delta]').forEach(el=>el.disabled=!ready||ref?.angle==null||(!ref.us&&!!el.dataset.delta)||
      (!!el.dataset.delta&&(ref.angle+Number(el.dataset.delta)<p[0][0]||ref.angle+Number(el.dataset.delta)>p.at(-1)[0])));
  }
  qa('[data-jog],[data-wheel],[data-drive]').forEach(el=>{
    el.disabled=gesture?.button!==el&&(!ready||!verified);
  });
  let last=d.last, parts=[];
  if(last){
    parts.push(last.text,last.result);
    if(last.pwm!==undefined)parts.push((last.valid?'':'未采信 · ')+'峰值 '+n(last.peak[0],1)+' / '+n(last.peak[1],1)+' counts/s，样本 '+last.samples);
  }
  q('#last-run').textContent=d.active?'本次：'+d.active:parts.join(' · ')||'还没有动作记录';
  q('#mark').disabled=!last?.valid||!last.side||!last.samples||!!d.active;
}
async function tick(){
  let data;
  try{const r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw Error('HTTP');data=await r.json();render(data);}
  catch(e){
    q('#link').textContent=data?'页面显示异常':'网页断开';q('#link').title=String(e);q('#link').classList.add('off');
    qa(controls).forEach(x=>x.disabled=true);
    if(gesture)stop(false);
  }
  setTimeout(tick,115);
}
async function frames(){
  if(!state||q('.vision').hidden||document.hidden){setTimeout(frames,800);return;}
  const img=q('#camera');
  try{
    const r=await fetch('/api/frame',{cache:'no-store'});
    if(!r.ok||r.status===204)throw Error('无画面');
    if(prevFrame)URL.revokeObjectURL(prevFrame);
    img.src=prevFrame=URL.createObjectURL(await r.blob());
    await img.decode();
    img.hidden=false;q('#video-empty').hidden=true;
  }catch(_){img.hidden=true;q('#video-empty').hidden=false;}
  setTimeout(frames,state.demo?2500:160);
}
q('#sim-key').addEventListener('click',async()=>{
  try{await post('sim-key',{pressed:!state?.sim_key});}
  catch(e){message(e.message,true);}
});
qa('.servo-stop').forEach(el=>el.addEventListener('click',()=>stop()));
qa('.deg').forEach(el=>el.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.repeat)el.closest('.servo-part').querySelector('[data-servo]').click();
}));
q('#stop').addEventListener('click',()=>stop());
q('#mark').addEventListener('click',async()=>{
  try{message((await post('mark')).text);}catch(e){message(e.message,true);}
});
function takeNum(s){return q(s).value.trim()===''?null:Number(q(s).value);}
function cancel(me,e){
  if(gesture!==me)return;
  message(e.message,true);stop(false);
}
async function keep(me){
  if(gesture!==me)return;
  if(document.hidden||performance.now()-stateAt>450){
    message('页面状态已过期，取消输出。',true);stop(false);return;
  }
  try{
    const result=await post('keep',{ticket:me.ticket});
    if(gesture!==me)return;
    if(result.done){
      if(me.role)message(result.valid?'本次输出完成，请核对实际位置。':'动作已中断，请核对实际位置。',!result.valid);
      clearGesture();
      if(me.held)message('持续动作已中止，请松开后重新操作。',true);
    }else me.timer=setTimeout(()=>keep(me),40);
  }catch(e){cancel(me,e);}
}
async function begin(el,data,held=false){
  if(el.disabled||gesture||stopping||document.hidden||performance.now()-stateAt>450||!state?.up||!state.control||state.sw1_down)return;
  const me={button:el,held,role:data.role,start:performance.now()};
  gesture=me;el.classList.add('held');
  try{
    const d=await post('prepare');
    // A release, STOP or focus loss invalidates even a delayed PREP response.
    if(gesture!==me)return;
    if(document.hidden||performance.now()-me.start>240)throw Error('准备超时，请重新操作');
    me.ticket=d.ticket;
    const started=await post('action',{...data,ticket:me.ticket});
    if(gesture!==me)return;
    message(started.text);
    me.timer=setTimeout(()=>keep(me),40);
  }catch(e){cancel(me,e);}
}
qa('[data-jog]').forEach(el=>el.addEventListener('click',()=>{
  const [side,direction]=el.dataset.jog.split(':');
  begin(el,{kind:'jog',side,direction,pwm:takeNum('#pwm'),ms:takeNum('#interval')});
}));
qa('[data-servo],[data-center],[data-delta]').forEach(el=>el.addEventListener('click',()=>{
  const role=el.closest('.servo-part').id, ref=state?.servo_refs[role];
  if(!ref)return;
  const deg=el.dataset.delta?Math.round((ref.angle+Number(el.dataset.delta))*100)/100:takeNum('#'+role+' .deg');
  const points=state.sensors.servo[role].points_deg_us;
  if(!el.dataset.center&&(!Number.isFinite(deg)||deg<points[0][0]||deg>points.at(-1)[0])){
    const feedback=q('#'+role+' .feedback');
    feedback.textContent='请输入 '+points[0][0]+' 到 '+points.at(-1)[0]+'° 范围内的目标角';
    feedback.classList.add('err');return;
  }
  begin(el,{kind:'servo',role,ref_us:ref.us,deg,center:!!el.dataset.center});
}));
function drive(el){
  const pwm=takeNum('#pwm');
  if(el.dataset.drive)begin(el,{kind:'drive',direction:el.dataset.drive,pwm},true);
  else{
    const [side,direction]=el.dataset.wheel.split(':');
    begin(el,{kind:'wheel',side,direction,pwm},true);
  }
}
qa('[data-drive],[data-wheel]').forEach(el=>{
  el.addEventListener('pointerdown',e=>{
    if(e.button!==0||!e.isPrimary||el.disabled)return;
    e.preventDefault();el.setPointerCapture(e.pointerId);drive(el);
  });
  el.addEventListener('lostpointercapture',()=>{if(gesture?.button===el)stop();});
  el.addEventListener('keydown',e=>{
    if([' ','Enter'].includes(e.key)){e.preventDefault();if(!e.repeat)drive(el);}
  });
  el.addEventListener('blur',()=>{if(gesture?.button===el)stop();});
});
window.addEventListener('keyup',e=>{if([' ','Enter'].includes(e.key)&&gesture?.held)stop();});
for(const name of ['pointerup','pointercancel'])window.addEventListener(name,()=>{if(gesture?.held)stop();});
window.addEventListener('keydown',e=>{
  if(e.key==='Escape')stop();
  if(e.repeat&&[' ','Enter'].includes(e.key)&&e.target.matches?.(controls))e.preventDefault();
});
for(const name of ['blur','offline','pagehide'])window.addEventListener(name,()=>{if(gesture)stop(false);});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&gesture)stop(false);});
tick();frames();
