"""Standalone offline B3 replay. No CDN, server, or device access."""
import json
from pathlib import Path

PAGE=r"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>工创 · B3 智能救援沙盘</title>
<style>
:root{color-scheme:dark;font:16px system-ui;background:#0a151c;color:#e5f1f2}
body{max-width:940px;margin:0 auto;padding:25px}
header{border-bottom:1px solid #34515d;margin-bottom:16px}
h1{margin:3px 0 6px;font-size:clamp(23px,5vw,36px)}
p{color:#9ab6c2;line-height:1.5} canvas{width:min(100%,660px);height:auto;background:#14262c;border:1px solid #34515d;border-radius:10px}
main{display:flex;align-items:flex-start;gap:18px;flex-wrap:wrap}.panel{min-width:170px}
.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0}
input{width:min(60vw,390px)} button,select{font:inherit;padding:6px 9px;border:1px solid #456773;border-radius:5px;background:#172d34;color:inherit}
#events{color:#f7c46c}small{color:#b3c6c5}
</style>
<header><small>训练工具 / B3 RESCUE</small><h1>工创 · 智能救援沙盘</h1>
<p>三米场地抽象为 20×20 格。俯视回放只用于仿真，不连接车。</p></header>
<main><canvas id="board" width="600" height="600" aria-label="比赛俯视回放"></canvas>
<div class="panel"><strong id="score"></strong><p id="clock"></p><p id="action"></p><p id="events"></p>
<small>◆ 黑：核心物资<br>■ 绿：普通物资<br>▬ 橙：伤员<br>■ 浅蓝：危险块<br>○ 白边：训练小车<br>○ 灰：对手模型</small></div></main>
<div class="controls"><button id="toggle">暂停</button><button id="back">回到开头</button>
<input id="slider" type="range" min="0" value="0" aria-label="回放进度">
<select id="speed" title="倍速"><option value="1">1×</option><option value="3" selected>3×</option><option value="8">8×</option></select></div>
<script>
const frames = __FRAMES__;
const $=id=>document.getElementById(id),ctx=$("board").getContext("2d"),L=30;
const colors={ordinary:"#67d888",core:"#111219",casualty:"#ff9858",danger:"#78d9fc"};
const ev={delivered_ordinary:"普通物资归区",delivered_core:"核心物资归区",delivered_casualty:"伤员归区",wrong_slot:"送错区",danger_delivered_or_out:"危险块违规",entered_opponent_zone:"进入对方安全区",rival_contact:"与对手接触",referee_separation:"裁判分离并重置车位",time_limit:"比赛时间到",first_delivery_training_stage:"首趟训练完成",all_rescued:"所有救援目标已归区",invalid_load:"转运数量违规",invalid_first_delivery:"首趟违规",stopped_15s:"停运 15 秒",start_timeout_assumption:"未按仿真时限离开发车位"};
let i=0,playing=true,last=performance.now();
$("slider").max=frames.length-1;
function square(x,y,c){ctx.fillStyle=c;ctx.fillRect(x*L,y*L,L,L)}
function car(p,d,c,player){
 if(!p)return;
 ctx.save();ctx.translate((p[0]+.5)*L,(p[1]+.5)*L);ctx.rotate(d*Math.PI/2);
 ctx.fillStyle=c;ctx.strokeStyle=player?"#fff7dd":"#10232b";ctx.lineWidth=2;ctx.beginPath();ctx.arc(0,0,11,0,Math.PI*2);ctx.fill();ctx.stroke();
 ctx.fillStyle="#fef6de";ctx.beginPath();ctx.moveTo(12,0);ctx.lineTo(1,-5);ctx.lineTo(1,5);ctx.fill();ctx.restore();
}
function draw(){
 const f=frames[i]; $("slider").value=i;
 ctx.fillStyle="#1c3438";ctx.fillRect(0,0,600,600);
 for(let x=0;x<20;x++)for(let y=0;y<20;y++){
  if((x<2||x>17)&&y>=3&&y<=16){square(x,y,y===9||y===10?"#80559b":x<2?"#854e5d":"#305c86");}
  ctx.strokeStyle="#99c8ca1e";ctx.strokeRect(x*L,y*L,L,L);
 }
 for(const [x,y] of f.rough){square(x,y,"#665740");ctx.strokeStyle="#cbaa6b";ctx.beginPath();ctx.moveTo(x*L+5,y*L+24);ctx.lineTo(x*L+24,y*L+5);ctx.stroke();}
 for(const [x,y] of f.blocks)square(x,y,"#738685");
 for(const [[x,y],k] of f.boxes){
  ctx.save();ctx.translate((x+.5)*L,(y+.5)*L);if(k==="core")ctx.rotate(Math.PI/4);
  ctx.fillStyle=colors[k];ctx.fillRect(-8,-8,k==="casualty"?21:16,16);ctx.strokeStyle="#e2ebdd";ctx.strokeRect(-8,-8,k==="casualty"?21:16,16);ctx.restore();
 }
 car(f.rival,0,"#9aa5a5",false);car(f.car,f.heading,f.team==="red"?"#f05c71":"#4d9bff",true);
 $("score").textContent=(f.team==="red"?"红队":"蓝队")+" "+f.score+" : "+f.other_score;
 $("clock").textContent=(f.steps*.2).toFixed(1)+" s · "+i+"/"+(frames.length-1);
 $("action").textContent=f.action===undefined?"就绪":"动作："+({wait:"停车",forward:"前进",reverse:"后退",left:"左转",right:"右转"}[f.action])+"  |  奖励 "+f.reward.toFixed(2);
 $("events").textContent=f.events.map(e=>ev[e]||e).join(" · ");
 $("toggle").textContent=playing?"暂停":"播放";
}
function tick(now){
 if(playing&&now-last>=200/Number($("speed").value)){
  if(i<frames.length-1)i++;else playing=false;
  last=now;draw();
 }requestAnimationFrame(tick);
}
$("toggle").onclick=()=>{if(i===frames.length-1)i=0;playing=!playing;draw();};
$("back").onclick=()=>{i=0;playing=false;draw();};
$("slider").oninput=e=>{i=Number(e.target.value);playing=false;draw();};
draw();requestAnimationFrame(tick);
</script>"""


def render(output,frames):
    path=Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    packed=json.dumps(frames,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    path.write_text(PAGE.replace("__FRAMES__",packed),encoding="utf-8")

