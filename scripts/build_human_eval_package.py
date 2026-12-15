#!/usr/bin/env python3
"""Build two offline, deidentified 200-item surgeon evaluation packages.

The rater-facing packages contain no reference answers, source identifiers, patient
identifiers, or model predictions. An author-only directory retains the linkage
needed for scoring and for filtering the four frozen model runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


VERSION = "surgeon_eval_200_v1"
PUBLIC_STUDY_NAME = "ESD-H200 Surgeon Evaluation"
PATIENTS = ["P12", "P16", "P18", "P20"]

TASKS = [
    "frame_bleeding_risk_recognition",
    "frame_phase_recognition",
    "frame_hemostasis_management_recognition",
    "frame_instrument_recognition",
    "clip_bleeding_risk_assessment",
    "clip_current_phase_recognition",
    "clip_bleeding_management_recognition",
]

TASK_TITLES = {
    "frame_bleeding_risk_recognition": "单帧：出血风险",
    "frame_phase_recognition": "单帧：ESD阶段",
    "frame_hemostasis_management_recognition": "单帧：出血管理活动",
    "frame_instrument_recognition": "单帧：可见器械（可多选）",
    "clip_bleeding_risk_assessment": "5秒序列：出血风险",
    "clip_current_phase_recognition": "5秒序列：ESD阶段",
    "clip_bleeding_management_recognition": "5秒序列：出血管理活动",
}

RISK = ["Low Bleeding Risk", "High Bleeding Risk"]
PHASE = [
    "Lesion Delineation",
    "Submucosal Injection",
    "Circumferential Incision",
    "Submucosal Dissection",
    "Resection Bed Management",
    "Specimen Retrieval / Procedure Completion",
]
HEMOSTASIS = [
    "Bleeding Assessment and Localization",
    "Preventive Vessel Treatment",
    "Field Clearing and Exposure",
    "Active Hemostasis with Electrosurgical Knife/Forceps",
]
NO_ACTIVITY = "No evident bleeding-management activity"
INSTRUMENT = [
    "Electrosurgical Knife",
    "Endoscopic Clip",
    "Electrothermal Forceps",
    "None",
]

CHOICES = {
    "frame_bleeding_risk_recognition": RISK,
    "frame_phase_recognition": PHASE,
    "frame_hemostasis_management_recognition": HEMOSTASIS,
    "frame_instrument_recognition": INSTRUMENT,
    "clip_bleeding_risk_assessment": RISK,
    "clip_current_phase_recognition": PHASE,
    "clip_bleeding_management_recognition": HEMOSTASIS + [NO_ACTIVITY],
}

CHOICE_ZH = {
    "Low Bleeding Risk": "低出血风险",
    "High Bleeding Risk": "高出血风险",
    "Lesion Delineation": "病灶界定（染色/标记）",
    "Submucosal Injection": "黏膜下注射",
    "Circumferential Incision": "环周切开",
    "Submucosal Dissection": "黏膜下剥离",
    "Resection Bed Management": "创面处理",
    "Specimen Retrieval / Procedure Completion": "标本取出/操作完成",
    "Bleeding Assessment and Localization": "出血评估与定位",
    "Preventive Vessel Treatment": "预防性血管处理",
    "Field Clearing and Exposure": "术野清理与暴露",
    "Active Hemostasis with Electrosurgical Knife/Forceps": "电刀/止血钳主动止血",
    "No evident bleeding-management activity": "无明显出血管理活动",
    "Electrosurgical Knife": "电外科刀",
    "Endoscopic Clip": "内镜夹",
    "Electrothermal Forceps": "电热止血钳",
    "None": "以上器械均不可见",
}

CLASS_QUOTAS = {
    "frame_bleeding_risk_recognition": {
        "Low Bleeding Risk": 14,
        "High Bleeding Risk": 14,
    },
    "frame_phase_recognition": {label: 5 for label in PHASE},
    "frame_hemostasis_management_recognition": {label: 7 for label in HEMOSTASIS},
    "frame_instrument_recognition": {label: 7 for label in INSTRUMENT},
    "clip_bleeding_risk_assessment": {
        "Low Bleeding Risk": 14,
        "High Bleeding Risk": 14,
    },
    "clip_current_phase_recognition": {label: 5 for label in PHASE},
    "clip_bleeding_management_recognition": {
        "Field Clearing and Exposure": 6,
        NO_ACTIVITY: 6,
        "Active Hemostasis with Electrosurgical Knife/Forceps": 6,
        "Bleeding Assessment and Localization": 5,
        "Preventive Vessel Treatment": 5,
    },
}

PATIENT_QUOTAS = {
    task: {patient: 7 for patient in PATIENTS}
    for task in TASKS
    if task not in {"frame_phase_recognition", "clip_current_phase_recognition"}
}
PATIENT_QUOTAS["frame_phase_recognition"] = {"P12": 8, "P16": 8, "P18": 7, "P20": 7}
PATIENT_QUOTAS["clip_current_phase_recognition"] = {"P12": 7, "P16": 7, "P18": 8, "P20": 8}

VARIANT_QUOTAS = {
    "frame_bleeding_risk_recognition": {0: 6, 1: 6, 2: 6, 3: 5, 4: 5},
    "frame_phase_recognition": {i: 6 for i in range(5)},
    "frame_hemostasis_management_recognition": {0: 5, 1: 6, 2: 6, 3: 6, 4: 5},
    "frame_instrument_recognition": {0: 5, 1: 5, 2: 6, 3: 6, 4: 6},
    "clip_bleeding_risk_assessment": {0: 6, 1: 5, 2: 5, 3: 6, 4: 6},
    "clip_current_phase_recognition": {i: 6 for i in range(5)},
    "clip_bleeding_management_recognition": {0: 6, 1: 6, 2: 5, 3: 5, 4: 6},
}

MODEL_DIRS = {
    "Qwen2.5-VL-7B ZS": "outputs/zero_shot/qwen25vl7b/test/predictions",
    "Qwen2.5-VL-7B LoRA seed42": (
        "outputs/lora_eval/qwen25vl7b_lora/seed_42_checkpoint-2710_test/predictions"
    ),
    "Qwen3-VL-4B ZS": "outputs/zero_shot/qwen3vl4b/test/predictions",
    "Qwen3-VL-4B LoRA seed42": (
        "outputs/lora_eval/qwen3vl4b_lora/seed_42_checkpoint-2711_test/predictions"
    ),
}

RATER_CONFIGS = {
    "A": {
        "role": "senior",
        "seed": "ESD-H200-RATER-A-ORDER-v1",
        "zip": "SEND_TO_SENIOR_ESD_H200_Rater_A_v1.zip",
        "folder": "ESD_H200_Rater_A_v1",
    },
    "B": {
        "role": "junior",
        "seed": "ESD-H200-RATER-B-ORDER-v1",
        "zip": "SEND_TO_JUNIOR_ESD_H200_Rater_B_v1.zip",
        "folder": "ESD_H200_Rater_B_v1",
    },
}


START_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESD-H200 Surgeon Evaluation</title>
<style>
:root{--navy:#15324b;--blue:#276d9c;--pale:#eef5f8;--line:#c9d7df;--ink:#1e2933;--muted:#60717d;--ok:#207a52;--warn:#a75d00}
*{box-sizing:border-box}body{margin:0;background:#f5f7f8;color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--navy);color:#fff;padding:12px 18px;box-shadow:0 2px 8px #0003}
.head{max-width:1260px;margin:auto;display:flex;align-items:center;gap:16px;flex-wrap:wrap}.brand{font-weight:700;font-size:18px}.meta{opacity:.88;font-size:13px;margin-right:auto}
.progressbox{min-width:220px}.progressline{height:8px;background:#ffffff35;border-radius:8px;overflow:hidden}.progressline span{display:block;height:100%;background:#78d6ad;width:0}.progresscopy{font-size:12px;margin-top:3px;text-align:right}
main{max-width:1260px;margin:18px auto;padding:0 16px 90px}.notice{background:#fff8e9;border:1px solid #e9ca8e;border-radius:9px;padding:10px 13px;font-size:13px;color:#66420c;margin-bottom:14px}
.card{background:white;border:1px solid var(--line);border-radius:12px;box-shadow:0 3px 15px #1630440e;overflow:hidden}.cardhead{padding:15px 18px 10px;border-bottom:1px solid #e8eef1;display:flex;gap:12px;align-items:flex-start}.badge{background:var(--pale);color:var(--navy);padding:5px 9px;border-radius:7px;font-size:13px;font-weight:650}.qid{margin-left:auto;color:var(--muted);font-size:13px}.question{padding:14px 18px 2px;font-size:16px;line-height:1.55}.hint{padding:0 18px 12px;color:var(--muted);font-size:13px}
.media{display:grid;grid-template-columns:repeat(5,minmax(130px,1fr));gap:8px;padding:8px 18px 16px}.media.single{grid-template-columns:minmax(300px,780px);justify-content:center}.frame{background:#071017;border-radius:8px;padding:4px;position:relative;cursor:zoom-in}.frame img{display:block;width:100%;height:auto;border-radius:5px}.ord{position:absolute;top:8px;left:8px;background:#000b;color:white;border-radius:5px;padding:3px 7px;font-size:12px}
.answers{border-top:1px solid #e8eef1;padding:14px 18px 18px;display:grid;grid-template-columns:repeat(2,minmax(260px,1fr));gap:9px}.option{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--line);border-radius:8px;padding:10px 12px;cursor:pointer;background:#fff}.option:hover{border-color:var(--blue);background:#f7fbfd}.option.selected{border-color:var(--blue);background:#edf7fc}.option input{margin-top:4px;transform:scale(1.15)}.canonical{font-weight:650}.zh{color:var(--muted);font-size:13px;margin-top:2px}
.uncertain{padding:0 18px 16px}.uncertain label{display:inline-flex;gap:8px;align-items:center;color:var(--warn);font-size:14px}
.toolbar{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid var(--line);box-shadow:0 -3px 12px #0001;padding:10px 16px;z-index:6}.tools{max-width:1260px;margin:auto;display:flex;gap:8px;align-items:center;flex-wrap:wrap}button,select{border:1px solid #aebdc6;background:#fff;color:var(--ink);border-radius:7px;padding:8px 12px;font:inherit;cursor:pointer}button:hover{border-color:var(--blue)}button.primary{background:var(--blue);border-color:var(--blue);color:#fff}button:disabled{opacity:.45;cursor:not-allowed}.spacer{flex:1}.save{font-size:12px;color:var(--ok)}
#modal{display:none;position:fixed;inset:0;background:#000e;z-index:20;align-items:center;justify-content:center;padding:24px}#modal.open{display:flex}#modal img{max-width:96vw;max-height:92vh;object-fit:contain}#modal button{position:absolute;right:18px;top:18px;background:#fff;font-size:18px}
@media(max-width:860px){.media{grid-template-columns:repeat(2,minmax(130px,1fr))}.answers{grid-template-columns:1fr}.progressbox{min-width:160px}.media.single{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><div class="head"><div><div class="brand" id="studyName"></div><div class="meta" id="raterMeta"></div></div><div class="progressbox"><div class="progressline"><span id="progressBar"></span></div><div class="progresscopy" id="progressText"></div></div></div></header>
<main>
<div class="notice">请独立作答。页面在本机浏览器自动保存；请勿清除浏览器数据、移动本文件夹或上传题目图像。正式作答前请先阅读同目录的说明和任务指南。</div>
<section class="card">
 <div class="cardhead"><div class="badge" id="taskTitle"></div><div class="qid" id="qid"></div></div>
 <div class="question" id="question"></div><div class="hint" id="hint"></div>
 <div class="media" id="media"></div><div class="answers" id="answers"></div>
 <div class="uncertain"><label><input type="checkbox" id="uncertain"> 对本题答案不确定（仍请选出最可能答案）</label></div>
</section>
</main>
<div class="toolbar"><div class="tools">
 <button id="prev">← 上一题</button><button id="next" class="primary">下一题 →</button>
 <select id="jump" title="跳转题目"></select><button id="nextUnanswered">下一未答题</button>
 <div class="spacer"></div><span class="save" id="saveState">已在本机保存</span>
 <button id="exportCsv">导出CSV</button><button id="exportJson" class="primary">导出JSON（请提交）</button>
</div></div>
<div id="modal"><button id="closeModal">关闭 ×</button><img id="modalImg" alt="放大图像"></div>
<script src="study_data.js"></script>
<script>
(()=>{
const pkg=window.STUDY_PACKAGE;if(!pkg){document.body.innerHTML='<p>无法读取 study_data.js，请确认文件夹完整。</p>';return}
const key='ESD_H200_RESPONSES_'+pkg.version+'_'+pkg.rater_id;let state={responses:{},updated_at:null};
try{const old=JSON.parse(localStorage.getItem(key)||'null');if(old&&old.responses)state=old}catch(e){}
let idx=0;const $=id=>document.getElementById(id);$('studyName').textContent=pkg.study_name;$('raterMeta').textContent='评估编号：'+pkg.rater_id+' ｜ 共 '+pkg.items.length+' 题';
function answered(item){const r=state.responses[item.study_item_id];return !!(r&&(Array.isArray(r.answer)?r.answer.length:r.answer))}
function save(){state.updated_at=new Date().toISOString();localStorage.setItem(key,JSON.stringify(state));$('saveState').textContent='已在本机保存 '+new Date().toLocaleTimeString()}
function updateProgress(){const n=pkg.items.filter(answered).length;$('progressText').textContent='已答 '+n+' / '+pkg.items.length+' ｜ 未答 '+(pkg.items.length-n);$('progressBar').style.width=(100*n/pkg.items.length)+'%';[...$('jump').options].forEach((o,i)=>{o.textContent=(i+1)+(answered(pkg.items[i])?' ✓':'')})}
function setAnswer(value){const item=pkg.items[idx];const old=state.responses[item.study_item_id]||{};state.responses[item.study_item_id]={answer:value,uncertain:!!old.uncertain,answered_at:new Date().toISOString()};save();renderAnswers();updateProgress()}
function renderAnswers(){const item=pkg.items[idx],host=$('answers'),saved=state.responses[item.study_item_id]||{},current=saved.answer;host.innerHTML='';item.choices.forEach(choice=>{const lab=document.createElement('label');lab.className='option';const inp=document.createElement('input');inp.type=item.answer_mode==='multiple'?'checkbox':'radio';inp.name='answer';inp.value=choice.value;const checked=Array.isArray(current)?current.includes(choice.value):current===choice.value;inp.checked=checked;if(checked)lab.classList.add('selected');inp.addEventListener('change',()=>{if(item.answer_mode==='multiple'){let vals=[...host.querySelectorAll('input:checked')].map(x=>x.value);if(choice.value==='None'&&inp.checked){vals=['None']}else if(choice.value!=='None'&&inp.checked){vals=vals.filter(x=>x!=='None')}setAnswer(vals)}else if(inp.checked){setAnswer(choice.value)}});const txt=document.createElement('div');txt.innerHTML='<div class="canonical"></div><div class="zh"></div>';txt.children[0].textContent=choice.value;txt.children[1].textContent=choice.zh;lab.append(inp,txt);host.append(lab)});$('uncertain').checked=!!saved.uncertain}
function render(){const item=pkg.items[idx];$('taskTitle').textContent=item.task_title;$('qid').textContent='第 '+(idx+1)+' / '+pkg.items.length+' 题 ｜ '+item.study_item_id;$('question').textContent=item.question;$('hint').textContent=item.images.length===5?'以下5幅图按时间顺序排列（每秒1帧）；请综合整个5秒序列判断。':'点击图像可放大。';const media=$('media');media.className='media'+(item.images.length===1?' single':'');media.innerHTML='';item.images.forEach((src,i)=>{const d=document.createElement('div');d.className='frame';const im=document.createElement('img');im.src='media/'+src;im.alt='题目图像 '+(i+1);im.addEventListener('click',()=>{$('modalImg').src=im.src;$('modal').classList.add('open')});d.append(im);if(item.images.length>1){const n=document.createElement('span');n.className='ord';n.textContent='第 '+(i+1)+' 秒';d.append(n)}media.append(d)});renderAnswers();$('uncertain').onchange=()=>{const old=state.responses[item.study_item_id]||{answer:item.answer_mode==='multiple'?[]:''};old.uncertain=$('uncertain').checked;old.answered_at=old.answered_at||new Date().toISOString();state.responses[item.study_item_id]=old;save()};$('prev').disabled=idx===0;$('next').disabled=idx===pkg.items.length-1;$('jump').value=String(idx);window.scrollTo({top:0,behavior:'instant'});updateProgress()}
function go(i){idx=Math.max(0,Math.min(pkg.items.length-1,i));render()}
$('jump').innerHTML=pkg.items.map((_,i)=>'<option value="'+i+'">'+(i+1)+'</option>').join('');$('jump').onchange=()=>go(Number($('jump').value));$('prev').onclick=()=>go(idx-1);$('next').onclick=()=>go(idx+1);$('nextUnanswered').onclick=()=>{for(let k=1;k<=pkg.items.length;k++){const j=(idx+k)%pkg.items.length;if(!answered(pkg.items[j])){go(j);return}}alert('全部题目均已作答。')};
function exportRows(){return pkg.items.map((item,order)=>{const r=state.responses[item.study_item_id]||{};return{study_version:pkg.version,rater_id:pkg.rater_id,display_order:order+1,study_item_id:item.study_item_id,task:item.task,answer:r.answer??(item.answer_mode==='multiple'?[]:''),uncertain:!!r.uncertain,answered_at:r.answered_at||null}})}
function download(name,content,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type}));a.download=name;document.body.append(a);a.click();setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove()},1000)}
function confirmIncomplete(){const n=pkg.items.filter(x=>!answered(x)).length;return !n||confirm('仍有 '+n+' 题未作答。是否仍然导出？')}
$('exportJson').onclick=()=>{if(!confirmIncomplete())return;const payload={study_name:pkg.study_name,study_version:pkg.version,rater_id:pkg.rater_id,exported_at:new Date().toISOString(),item_count:pkg.items.length,answered_count:pkg.items.filter(answered).length,responses:exportRows()};download('ESD_H200_Rater_'+pkg.rater_id+'_responses.json',JSON.stringify(payload,null,2),'application/json;charset=utf-8')};
$('exportCsv').onclick=()=>{if(!confirmIncomplete())return;const rows=exportRows(),cols=['study_version','rater_id','display_order','study_item_id','task','answer','uncertain','answered_at'];const q=v=>'"'+String(Array.isArray(v)?v.join('|'):(v??'')).replaceAll('"','""')+'"';const csv='\ufeff'+[cols.join(','),...rows.map(r=>cols.map(c=>q(r[c])).join(','))].join('\r\n');download('ESD_H200_Rater_'+pkg.rater_id+'_responses.csv',csv,'text/csv;charset=utf-8')};
$('closeModal').onclick=()=>$('modal').classList.remove('open');$('modal').onclick=e=>{if(e.target===$('modal'))$('modal').classList.remove('open')};document.addEventListener('keydown',e=>{if(e.key==='Escape')$('modal').classList.remove('open')});render();
})();
</script>
</body></html>
"""


TASK_GUIDE_HTML = r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ESD-H200任务指南</title><style>body{max-width:980px;margin:36px auto;padding:0 22px;font-family:system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;line-height:1.65;color:#24323c}h1,h2{color:#173f5d}h2{margin-top:30px;border-bottom:1px solid #d9e2e8;padding-bottom:6px}.box{background:#f1f7fa;border-left:4px solid #2b759e;padding:10px 14px}.warn{background:#fff7e8;border-left-color:#b46c00}code{background:#edf1f3;padding:2px 5px;border-radius:4px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #cbd7dd;padding:8px;vertical-align:top}th{background:#edf4f7;text-align:left}</style></head><body>
<h1>ESD-H200 外科医生评估：任务指南</h1>
<div class="box"><b>统一原则：</b>请依据当前题目显示的单帧或按时间顺序排列的5帧作答，不推断未显示的未来信息。每题必须从页面给出的规范标签中选择；如不确定，仍选最可能答案，并勾选“不确定”。</div>
<h2>1. 图像与序列</h2><ul><li>单帧题：只依据该图像。</li><li>5秒序列题：5幅图从左到右为第1—5秒，每秒1帧；综合整个序列选择最合适标签。</li><li>点击任一图像可以放大。</li></ul>
<h2>2. 出血风险</h2><p>在 <code>Low Bleeding Risk（低出血风险）</code> 与 <code>High Bleeding Risk（高出血风险）</code> 中二选一。请按照可见术野表现和您的临床判断选择；序列题要求标签能概括该5秒稳定片段。</p>
<h2>3. ESD阶段</h2><table><tr><th>页面标签</th><th>含义</th></tr>
<tr><td>Lesion Delineation</td><td>病灶染色、边界识别或病灶标记。</td></tr><tr><td>Submucosal Injection</td><td>黏膜下注射。</td></tr><tr><td>Circumferential Incision</td><td>黏膜切开/环周切开。</td></tr><tr><td>Submucosal Dissection</td><td>黏膜下剥离。</td></tr><tr><td>Resection Bed Management</td><td>切除后创面检查和处理。</td></tr><tr><td>Specimen Retrieval / Procedure Completion</td><td>标本取出、体外相关操作或操作完成。</td></tr></table>
<h2>4. 出血管理活动</h2><table><tr><th>页面标签</th><th>归入该标签的活动</th></tr>
<tr><td>Bleeding Assessment and Localization</td><td>初始出血评估、出血点识别、处理后再评估。</td></tr><tr><td>Preventive Vessel Treatment</td><td>使用电外科刀进行血管预凝固等预防性处理。</td></tr><tr><td>Field Clearing and Exposure</td><td>水泵冲洗、电刀水射流冲洗、充气、牵引等术野清理或暴露。</td></tr><tr><td>Active Hemostasis with Electrosurgical Knife/Forceps</td><td>使用电外科刀或电热止血钳进行主动止血。</td></tr><tr><td>No evident bleeding-management activity</td><td>无明显出血管理活动；仅在5秒出血管理序列题中提供。</td></tr></table>
<h2>5. 可见器械（唯一多选题）</h2><p>可多选 <code>Electrosurgical Knife（电外科刀）</code>、<code>Endoscopic Clip（内镜夹）</code>、<code>Electrothermal Forceps（电热止血钳）</code>。若三者均不可见，选择 <code>None</code>；<code>None</code> 不可与其他项同时选择。</p>
<h2>6. 作答与提交</h2><ol><li>解压整个压缩包后，用Chrome、Edge或Firefox双击打开 <code>start.html</code>。</li><li>答案会自动保存在当前浏览器本机；建议一次使用同一台电脑和同一浏览器完成。</li><li>完成后点击“导出JSON（请提交）”，将导出的JSON文件通过研究负责人指定的安全渠道发送。</li><li>CSV仅供本人核对；正式提交以JSON为准。</li></ol>
<div class="box warn"><b>资料安全：</b>图像仅限本研究评估使用。不得上传到公开网站、云端AI/聊天工具或第三方网盘，不得转发他人。请通过研究负责人指定的安全方式接收和回传，并在收到通知后删除本地副本。</div>
</body></html>"""


README_TEMPLATE = """ESD-H200 外科医生评估（评估编号：Rater {rater_id}）
============================================================

本压缩包含200道ESD图像/5秒序列题。预计用时约60–90分钟；可以分段完成。

开始前
1. 将整个压缩包解压到本机文件夹；不要直接在压缩包预览窗口内运行。
2. 先双击阅读 TASK_GUIDE.html。
3. 使用Chrome、Edge或Firefox双击打开 start.html。

作答规则
- 请独立完成，不查看其他评估者答案，也不使用任何AI工具。
- 每题从页面给出的标签中选择；器械题可多选，其余题目单选。
- 不确定时仍选择最可能答案，并勾选“不确定”。
- 页面会在当前浏览器本机自动保存。请始终使用同一台电脑和同一浏览器，且不要清除浏览器数据。

完成与回传
1. 确认页面顶部显示“已答 200 / 200”。
2. 点击“导出JSON（请提交）”。
3. 将导出的 ESD_H200_Rater_{rater_id}_responses.json 通过研究负责人指定的安全渠道回传。
4. CSV是可选备份；正式提交以JSON文件为准。

资料安全
- 图像仅限本研究评估使用，不得转发。
- 不得上传到公开网站、云端AI/聊天工具或第三方网盘。
- 请按研究负责人要求安全保存，并在收到通知后删除本地副本。

如页面无法显示图像，请确认：已经完整解压；start.html、study_data.js和media文件夹位于同一目录；未单独移动任何文件。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def assistant_text(row: dict[str, Any]) -> str:
    if "gold" in row:
        return str(row["gold"]).strip()
    for msg in reversed(row.get("messages", [])):
        if msg.get("role") == "assistant":
            return str(msg.get("content", "")).strip()
    raise RuntimeError(f"Missing reference answer for {row.get('sample_id')}")


def user_question(row: dict[str, Any]) -> str:
    for msg in row.get("messages", []):
        if msg.get("role") == "user":
            text = str(msg.get("content", ""))
            text = re.sub(r"(?:<image>\s*)+", "", text).strip()
            return re.sub(r"\s+", " ", text)
    raise RuntimeError(f"Missing user prompt for {row.get('sample_id')}")


def frame_no(path: str) -> int:
    match = re.search(r"(\d+)(?=\.[^.]+$)", path)
    if not match:
        raise RuntimeError(f"Cannot parse frame number: {path}")
    return int(match.group(1))


def stable_unit(text: str) -> float:
    value = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    return value / float(2**64 - 1)


def build_candidates(project: Path) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for task in TASKS:
        path = project / "swift_jsonl" / "eval" / "test" / f"{task}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        for row in read_jsonl(path):
            images = [str(x) for x in row.get("images", [])]
            if len(images) not in {1, 5}:
                raise RuntimeError(f"Unexpected image count for {row.get('sample_id')}: {len(images)}")
            for rel in images:
                if not (project / rel).is_file():
                    raise FileNotFoundError(project / rel)
            gold = assistant_text(row)
            if gold not in CLASS_QUOTAS[task]:
                raise RuntimeError(f"Unexpected answer {gold!r} in {task}")
            patient = str(row.get("patient_id", ""))
            variant = int(row.get("question_variant"))
            anchor = int(row.get("frame_number", min(frame_no(x) for x in images)))
            segment = str(row.get("segment_id", patient))
            candidates.append(
                {
                    "task": task,
                    "sample_id": str(row["sample_id"]),
                    "patient_id": patient,
                    "segment_id": segment,
                    "question_variant": variant,
                    "prompt_variant": row.get("prompt_variant"),
                    "gold": gold,
                    "question": user_question(row),
                    "source_images": images,
                    "anchor_frame": anchor,
                    "near_group": f"{segment}|{anchor // 300}",
                    "source_row": row,
                }
            )
    return candidates


def add_constraint(
    row_index: list[int],
    col_index: list[int],
    values: list[float],
    lower: list[float],
    upper: list[float],
    indices: Iterable[int],
    lo: float,
    hi: float,
) -> None:
    r = len(lower)
    idxs = list(indices)
    if not idxs:
        raise RuntimeError("Empty optimization constraint")
    row_index.extend([r] * len(idxs))
    col_index.extend(idxs)
    values.extend([1.0] * len(idxs))
    lower.append(lo)
    upper.append(hi)


def solve_selection(
    candidates: list[dict[str, Any]],
    *,
    enforce_near: bool,
    enforce_unique_media: bool,
) -> tuple[list[dict[str, Any]], str]:
    n = len(candidates)
    row_index: list[int] = []
    col_index: list[int] = []
    values: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    by_task_class: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_task_patient: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_task_variant: dict[tuple[str, int], list[int]] = defaultdict(list)
    by_task_near: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_media: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(candidates):
        task = item["task"]
        by_task_class[(task, item["gold"])].append(i)
        by_task_patient[(task, item["patient_id"])].append(i)
        by_task_variant[(task, item["question_variant"])].append(i)
        by_task_near[(task, item["near_group"])].append(i)
        for media in item["source_images"]:
            by_media[media].append(i)

    for task in TASKS:
        for label, quota in CLASS_QUOTAS[task].items():
            add_constraint(row_index, col_index, values, lower, upper, by_task_class[(task, label)], quota, quota)
        for patient, quota in PATIENT_QUOTAS[task].items():
            add_constraint(row_index, col_index, values, lower, upper, by_task_patient[(task, patient)], quota, quota)
        for variant, quota in VARIANT_QUOTAS[task].items():
            add_constraint(row_index, col_index, values, lower, upper, by_task_variant[(task, variant)], quota, quota)

    if enforce_near:
        for idxs in by_task_near.values():
            if len(idxs) > 1:
                add_constraint(row_index, col_index, values, lower, upper, idxs, -math.inf, 1)
    if enforce_unique_media:
        for idxs in by_media.values():
            if len(idxs) > 1:
                add_constraint(row_index, col_index, values, lower, upper, idxs, -math.inf, 1)

    matrix = coo_matrix((values, (row_index, col_index)), shape=(len(lower), n)).tocsr()
    constraint = LinearConstraint(matrix, np.array(lower), np.array(upper))
    objective = np.array(
        [stable_unit("ESD-H200-SELECTION-v1|" + item["sample_id"]) for item in candidates],
        dtype=float,
    )
    result = milp(
        objective,
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=constraint,
        options={"presolve": True, "time_limit": 300, "mip_rel_gap": 0.0, "disp": True},
    )
    mode = f"near_10s={'on' if enforce_near else 'off'};unique_media={'on' if enforce_unique_media else 'off'}"
    if not result.success or result.x is None:
        raise RuntimeError(f"MILP failed ({mode}): status={result.status}, {result.message}")
    selected = [item for item, value in zip(candidates, result.x) if value > 0.5]
    if len(selected) != 200:
        raise RuntimeError(f"Expected 200 selected rows, got {len(selected)}")
    return selected, mode


def select_with_fallback(candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    errors: list[str] = []
    for near, media in [(True, True), (True, False), (False, False)]:
        try:
            return solve_selection(candidates, enforce_near=near, enforce_unique_media=media)
        except RuntimeError as exc:
            errors.append(str(exc))
            print(f"Selection attempt failed: {exc}", file=sys.stderr)
    raise RuntimeError("All sampling modes failed:\n" + "\n".join(errors))


def canonical_instrument_set(text: str) -> tuple[str, ...]:
    clean = str(text).strip()
    if clean.lower() == "none":
        return ("None",)
    found = [label for label in INSTRUMENT[:-1] if label.lower() in clean.lower()]
    return tuple(sorted(found)) if found else (clean.lower(),)


def is_correct(task: str, prediction: str, reference: str) -> bool:
    if task == "frame_instrument_recognition":
        return canonical_instrument_set(prediction) == canonical_instrument_set(reference)
    return str(prediction).strip().lower() == str(reference).strip().lower()


def order_items(selected: list[dict[str, Any]], seed: str) -> list[dict[str, Any]]:
    ordered = list(selected)
    rng = random.Random(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:16], "big"))
    rng.shuffle(ordered)
    return ordered


def hardlink_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def public_item(item: dict[str, Any], media_names: dict[str, str]) -> dict[str, Any]:
    return {
        "study_item_id": item["study_item_id"],
        "task": item["task"],
        "task_title": TASK_TITLES[item["task"]],
        "question": item["question"],
        "answer_mode": "multiple" if item["task"] == "frame_instrument_recognition" else "single",
        "choices": [{"value": x, "zh": CHOICE_ZH[x]} for x in CHOICES[item["task"]]],
        "images": [media_names[x] for x in item["source_images"]],
    }


def zip_folder(folder: Path, destination: Path) -> None:
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=str(Path(folder.name) / path.relative_to(folder)))


def build_rater_package(
    project: Path,
    output: Path,
    selected: list[dict[str, Any]],
    media_names: dict[str, str],
    rater_id: str,
    created_at: str,
) -> dict[str, Any]:
    cfg = RATER_CONFIGS[rater_id]
    folder = output / cfg["folder"]
    folder.mkdir(parents=True, exist_ok=False)
    media_dir = folder / "media"
    media_dir.mkdir()
    for source, opaque in sorted(media_names.items(), key=lambda x: x[1]):
        hardlink_or_copy(project / source, media_dir / opaque)

    ordered = order_items(selected, cfg["seed"])
    data = {
        "study_name": PUBLIC_STUDY_NAME,
        "version": VERSION,
        "rater_id": rater_id,
        "items": [public_item(item, media_names) for item in ordered],
    }
    (folder / "study_data.js").write_text(
        "window.STUDY_PACKAGE = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    (folder / "start.html").write_text(START_HTML, encoding="utf-8")
    (folder / "TASK_GUIDE.html").write_text(TASK_GUIDE_HTML, encoding="utf-8")
    (folder / "README_请先阅读.txt").write_text(README_TEMPLATE.format(rater_id=rater_id), encoding="utf-8")
    manifest = {
        "study_name": PUBLIC_STUDY_NAME,
        "version": VERSION,
        "rater_id": rater_id,
        "created_at": created_at,
        "item_count": len(ordered),
        "media_file_count": len(media_names),
        "task_counts": dict(sorted(Counter(x["task"] for x in ordered).items())),
        "files": ["start.html", "study_data.js", "TASK_GUIDE.html", "README_请先阅读.txt", "media/"],
    }
    write_json(folder / "package_manifest.json", manifest)
    zip_path = output / cfg["zip"]
    zip_folder(folder, zip_path)
    return {
        "rater_id": rater_id,
        "role": cfg["role"],
        "folder": str(folder),
        "zip": str(zip_path),
        "zip_size_bytes": zip_path.stat().st_size,
        "zip_sha256": sha256(zip_path),
        "display_order": [x["study_item_id"] for x in ordered],
    }


def load_model_rows(project: Path, selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected_by_sample = {item["sample_id"]: item for item in selected}
    output: list[dict[str, Any]] = []
    for condition, rel_dir in MODEL_DIRS.items():
        pred_dir = project / rel_dir
        for task in TASKS:
            path = pred_dir / f"{task}.predictions.jsonl"
            if not path.exists():
                raise FileNotFoundError(path)
            matched: set[str] = set()
            for row in read_jsonl(path):
                sample_id = str(row.get("sample_id", ""))
                item = selected_by_sample.get(sample_id)
                if item is None:
                    continue
                prediction = str(row.get("prediction", "")).strip()
                output.append(
                    {
                        "study_item_id": item["study_item_id"],
                        "sample_id": sample_id,
                        "task": task,
                        "model_condition": condition,
                        "reference_answer": item["gold"],
                        "prediction": prediction,
                        "correct": is_correct(task, prediction, item["gold"]),
                    }
                )
                matched.add(sample_id)
            expected = {x["sample_id"] for x in selected if x["task"] == task}
            if matched != expected:
                missing = sorted(expected - matched)
                raise RuntimeError(f"{condition}/{task}: missing {len(missing)} predictions: {missing[:3]}")
    return output


def distribution_report(selected: list[dict[str, Any]], sampling_mode: str) -> dict[str, Any]:
    by_task: dict[str, Any] = {}
    for task in TASKS:
        rows = [x for x in selected if x["task"] == task]
        by_task[task] = {
            "n": len(rows),
            "class": dict(sorted(Counter(x["gold"] for x in rows).items())),
            "patient": dict(sorted(Counter(x["patient_id"] for x in rows).items())),
            "question_variant": {str(k): v for k, v in sorted(Counter(x["question_variant"] for x in rows).items())},
            "near_10s_group_duplicates": sum(v - 1 for v in Counter(x["near_group"] for x in rows).values() if v > 1),
        }
    all_images = [img for x in selected for img in x["source_images"]]
    return {
        "version": VERSION,
        "sampling_mode": sampling_mode,
        "item_count": len(selected),
        "global_patient": dict(sorted(Counter(x["patient_id"] for x in selected).items())),
        "global_question_variant": {str(k): v for k, v in sorted(Counter(x["question_variant"] for x in selected).items())},
        "source_media_references": len(all_images),
        "unique_source_media": len(set(all_images)),
        "duplicate_source_media_references": len(all_images) - len(set(all_images)),
        "by_task": by_task,
    }


def validate_distribution(report: dict[str, Any]) -> None:
    if report["item_count"] != 200:
        raise AssertionError(report["item_count"])
    if report["global_patient"] != {p: 50 for p in PATIENTS}:
        raise AssertionError(report["global_patient"])
    if report["global_question_variant"] != {str(i): 40 for i in range(5)}:
        raise AssertionError(report["global_question_variant"])
    for task in TASKS:
        actual = report["by_task"][task]
        if actual["class"] != dict(sorted(CLASS_QUOTAS[task].items())):
            raise AssertionError((task, "class", actual["class"]))
        if actual["patient"] != dict(sorted(PATIENT_QUOTAS[task].items())):
            raise AssertionError((task, "patient", actual["patient"]))
        expected_variant = {str(k): v for k, v in sorted(VARIANT_QUOTAS[task].items())}
        if actual["question_variant"] != expected_variant:
            raise AssertionError((task, "variant", actual["question_variant"]))


def validate_rater_folder(folder: Path, expected_ids: set[str]) -> dict[str, Any]:
    data_text = (folder / "study_data.js").read_text(encoding="utf-8")
    prefix = "window.STUDY_PACKAGE = "
    if not data_text.startswith(prefix) or not data_text.rstrip().endswith(";"):
        raise AssertionError("Invalid study_data.js wrapper")
    data = json.loads(data_text[len(prefix) :].strip()[:-1])
    ids = [x["study_item_id"] for x in data["items"]]
    if len(ids) != 200 or len(set(ids)) != 200 or set(ids) != expected_ids:
        raise AssertionError("Public item IDs do not match selected set")
    media_refs = [name for item in data["items"] for name in item["images"]]
    media_files = sorted(x.name for x in (folder / "media").iterdir() if x.is_file())
    if set(media_refs) != set(media_files):
        raise AssertionError("Media references/files mismatch")
    if not all(re.fullmatch(r"M\d{4}\.png", name) for name in media_files):
        raise AssertionError("Non-opaque media filename")

    forbidden = [
        r"\bgold\b",
        r"reference_answer",
        r"patient_id",
        r"segment_id",
        r"sample_id",
        r"source_images",
        r"model_condition",
        r"\bP12\b",
        r"\bP16\b",
        r"\bP18\b",
        r"\bP20\b",
    ]
    leaks: list[str] = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".html", ".js", ".json", ".txt", ".csv"}:
            text = path.read_text(encoding="utf-8")
            for pattern in forbidden:
                if re.search(pattern, text, flags=re.IGNORECASE):
                    leaks.append(f"{path.name}:{pattern}")
    if leaks:
        raise AssertionError("Rater-facing information leak: " + ", ".join(leaks))

    subprocess.run(["node", "--check", str(folder / "study_data.js")], check=True, capture_output=True, text=True)
    return {"item_count": len(ids), "media_file_count": len(media_files), "ids": ids}


def validate_zip(path: Path, folder_name: str) -> None:
    with zipfile.ZipFile(path, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise AssertionError(f"Corrupt ZIP entry: {bad}")
        names = set(archive.namelist())
        for required in ["start.html", "study_data.js", "TASK_GUIDE.html", "README_请先阅读.txt", "package_manifest.json"]:
            if f"{folder_name}/{required}" not in names:
                raise AssertionError(f"Missing from ZIP: {required}")


def write_sampling_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Surgeon evaluation 200-item sampling report",
        "",
        f"- Version: `{VERSION}`",
        f"- Items: {report['item_count']}",
        f"- Sampling constraints: `{report['sampling_mode']}`",
        f"- Unique media: {report['unique_source_media']} / {report['source_media_references']} references",
        f"- Global patient allocation: `{report['global_patient']}`",
        f"- Global question-variant allocation: `{report['global_question_variant']}`",
        "",
        "| Task | n | Class allocation | Patient allocation | Variant allocation |",
        "|---|---:|---|---|---|",
    ]
    for task in TASKS:
        x = report["by_task"][task]
        lines.append(
            f"| {task} | {x['n']} | {json.dumps(x['class'], ensure_ascii=False)} | "
            f"{json.dumps(x['patient'], ensure_ascii=False)} | {json.dumps(x['question_variant'], ensure_ascii=False)} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    project = args.project_root.resolve()
    output = args.output_root.resolve()
    if output.exists():
        if not args.force:
            raise FileExistsError(f"Output exists; use --force to rebuild: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    author = output / "author_only_DO_NOT_SEND"
    author.mkdir()
    (author / "README_DO_NOT_SEND.txt").write_text(
        "AUTHOR-ONLY. DO NOT SEND THIS DIRECTORY TO RATERS.\n"
        "It contains source linkage, reference answers, model predictions, and rater-role mapping.\n",
        encoding="utf-8",
    )

    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    candidates = build_candidates(project)
    selected, sampling_mode = select_with_fallback(candidates)
    selected.sort(key=lambda x: (TASKS.index(x["task"]), x["sample_id"]))
    for i, item in enumerate(selected, 1):
        item["study_item_id"] = f"ESD-H200-{i:03d}"

    all_source_media = sorted({image for item in selected for image in item["source_images"]})
    media_names = {source: f"M{i:04d}.png" for i, source in enumerate(all_source_media, 1)}

    private_manifest: list[dict[str, Any]] = []
    for item in selected:
        private_manifest.append(
            {
                "study_item_id": item["study_item_id"],
                "sample_id": item["sample_id"],
                "task": item["task"],
                "patient_id": item["patient_id"],
                "segment_id": item["segment_id"],
                "question_variant": item["question_variant"],
                "prompt_variant": item["prompt_variant"],
                "reference_answer": item["gold"],
                "question": item["question"],
                "source_images": item["source_images"],
                "package_media": [media_names[x] for x in item["source_images"]],
                "anchor_frame": item["anchor_frame"],
                "near_10s_group": item["near_group"],
            }
        )
    write_jsonl(author / "manifest_with_reference_answers.jsonl", private_manifest)

    report = distribution_report(selected, sampling_mode)
    validate_distribution(report)
    write_json(author / "sampling_report.json", report)
    write_sampling_markdown(author / "sampling_report.md", report)

    packages = []
    for rater_id in ["A", "B"]:
        packages.append(build_rater_package(project, output, selected, media_names, rater_id, created_at))

    expected_ids = {x["study_item_id"] for x in selected}
    validations: dict[str, Any] = {}
    for pkg in packages:
        folder = Path(pkg["folder"])
        validations[pkg["rater_id"]] = validate_rater_folder(folder, expected_ids)
        validate_zip(Path(pkg["zip"]), folder.name)
    if packages[0]["display_order"] == packages[1]["display_order"]:
        raise AssertionError("Rater A and B display orders are identical")

    model_rows = load_model_rows(project, selected)
    write_jsonl(author / "model_predictions_on_subset.jsonl", model_rows)
    model_accuracy: dict[str, dict[str, Any]] = {}
    for condition in MODEL_DIRS:
        condition_rows = [x for x in model_rows if x["model_condition"] == condition]
        task_accuracy = {}
        for task in TASKS:
            task_rows = [x for x in condition_rows if x["task"] == task]
            task_accuracy[task] = {
                "n": len(task_rows),
                "correct": sum(x["correct"] for x in task_rows),
                "accuracy": sum(x["correct"] for x in task_rows) / len(task_rows),
            }
        model_accuracy[condition] = {
            "n": len(condition_rows),
            "correct": sum(x["correct"] for x in condition_rows),
            "micro_accuracy": sum(x["correct"] for x in condition_rows) / len(condition_rows),
            "by_task": task_accuracy,
        }
    write_json(author / "model_accuracy_on_subset.json", model_accuracy)

    role_map = {
        "A": "senior surgeon",
        "B": "junior surgeon",
        "note": "Rater-facing materials use only A/B; role labels are author-only.",
    }
    write_json(author / "rater_role_map.json", role_map)
    write_json(author / "rater_display_orders.json", {x["rater_id"]: x["display_order"] for x in packages})

    hash_entries = []
    for path in sorted(output.glob("*.zip")) + sorted(author.glob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            hash_entries.append((sha256(path), str(path.relative_to(output))))
    (author / "SHA256SUMS.txt").write_text(
        "".join(f"{digest}  {name}\n" for digest, name in hash_entries), encoding="utf-8"
    )

    build_summary = {
        "version": VERSION,
        "created_at": created_at,
        "candidate_count": len(candidates),
        "selection": report,
        "packages": [
            {k: v for k, v in pkg.items() if k not in {"display_order"}} for pkg in packages
        ],
        "validation": {
            "same_200_item_set": True,
            "different_display_orders": True,
            "distribution_constraints_passed": True,
            "media_references_complete": True,
            "public_information_leak_scan_passed": True,
            "javascript_syntax_passed": True,
            "zip_integrity_passed": True,
            "four_model_prediction_sets_complete": len(model_rows) == 4 * 200,
        },
        "author_only_directory": str(author),
    }
    write_json(output / "BUILD_SUMMARY.json", build_summary)
    print(json.dumps(build_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
