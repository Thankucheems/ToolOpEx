
"""Deploy and drive OP13 (pilot -> stageA -> stageB) following the house pattern."""
import argparse
import json
import subprocess
import tarfile

from ..op5_rules.remote_local import remote
from ..op_direct.common import E, ROOT
from ..operation_experts.local import HOST, NAME, REMOTE, SCP
from .queue import DATA, DATA_FILES, MODULE_FILES, RUN, jobs


def deploy():
    RUN.mkdir(exist_ok=False)
    sources = {f"operation_pyramid/{f}": E.sha(ROOT / "operation_pyramid" / f) for f in MODULE_FILES}
    for f in DATA_FILES:
        assert (DATA / f).exists(), f
    E.write(RUN / "DESIGN.json", dict(
        sources=sources,
        changes=["clean stack: raw Llama-3.2-3B + fresh q/v LoRA (no legacy anchors/features)",
                 "answer-side field-state injection; bitwise plain path at zero scales",
                 "three loss regions mapped 1:1 to architecture; four independent expert slots",
                 "token-level class-agnostic copy/bind supervision for compound fields",
                 "semantic scoring with P1 program layer as primary metric"]))
    archive = RUN / "DEPLOY.tar.gz"
    with tarfile.open(archive, "w:gz") as out:
        out.add(RUN / "DESIGN.json", arcname=f"runs/{RUN.name}/DESIGN.json")
        for rel in sources:
            out.add(ROOT / rel, arcname=f"operation_pyramid/{rel.split('/')[-1]}")
        for f in DATA_FILES:
            out.add(DATA / f, arcname=f"runs/CYCLE3_DATA_V1/{f}")
    target = REMOTE + "_op13.tar.gz"
    subprocess.run([*SCP, str(archive), HOST + ":" + target], check=True)
    result = remote(f"""
import hashlib,json,subprocess,sys,tarfile
from pathlib import Path
p=Path({REMOTE!r});a=Path({target!r})
assert not (p/'operation_pyramid').exists() and not (p/'runs'/{RUN.name!r}).exists()
assert hashlib.sha256(a.read_bytes()).hexdigest()=={E.sha(archive)!r}
with tarfile.open(a) as f:f.extractall(p,filter='data')
subprocess.run([sys.executable,'-m',{NAME!r}+'.operation_pyramid.queue','prepare'],cwd=p.parent,check=True)
print(json.dumps(dict(deployed=True,remote_root=str(p))))
""")
    E.write(RUN / "DEPLOY_RECEIPT.json", result)
    subprocess.run([*SCP, HOST + ":" + f"{REMOTE}/runs/{RUN.name}/PLAN.json", str(RUN / "PLAN.json")], check=True)
    print(json.dumps(result), flush=True)


def launch(stage):
    folder = stage.upper()
    result = remote(f"""
import json,os,pwd,subprocess,sys,time
from pathlib import Path
p=Path({REMOTE!r});sys.path.insert(0,str(p.parent))
from {NAME}.op_direct.common import E
from {NAME}.op_direct.wait_exit import start_ticks
r=p/'runs'/{RUN.name!r}; tag={folder!r}
assert not (r/tag).exists() and not (r/(tag+'_LAUNCH.json')).exists()
if {stage!r}!='pilot':
 pilots=[E.read(r/('PILOT_S20270211_'+a)/'PREFLIGHT.json') for a in ('plain','experts')]
 assert all(x['passed'] and x['zero_increment'] for x in pilots)
 peak=max(float(x['peak_reserved_GiB']) for x in pilots)
else:
 peak=10.0  # measured 8.71 GiB on same-scale 3B bf16 pilots (OP10/OP11)
if {stage!r}=='stageB':
 for seed in (20270211,20270225):
  assert E.read(r/('S%d_plain'%seed)/'EXIT.json')['exit_code']==0
  assert (r/('S%d_plain'%seed)/'TRAIN.json').exists()
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
owners=[]
for row in apps.splitlines():
 gpu,pid,memory=map(str.strip,row.split(','));proc=Path('/proc')/pid
 try: owners.append(dict(gpu=gpu,pid=pid,used_mib=memory,owner=pwd.getpwuid(proc.stat().st_uid).pw_name))
 except FileNotFoundError: pass
dmon=subprocess.check_output(['nvidia-smi','dmon','-s','um','-c','3'],text=True)
remaining={{a[0]:int(a[3]) for a in [list(map(str.strip,line.split(','))) for line in gpus.splitlines()]}}
assigned=[]
for _ in range({len(jobs(stage))}):
 eligible=[g for g in remaining if remaining[g]>=(peak+5)*1024]
 if not eligible:break
 g=max(eligible,key=lambda g:(-assigned.count(g),remaining[g]))
 assigned.append(g);remaining[g]-=(peak+5)*1024
assert assigned,'no measured GPU slot'
E.write(r/(tag+'_RESOURCE.json'),dict(gpus=gpus,processes=owners,dmon=dmon,assigned=assigned,peak=peak,at=time.time()))
cmd=[sys.executable,'-u','-m',{NAME!r}+'.operation_pyramid.queue','run',{stage!r},'--gpus',','.join(assigned)]
deps='/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP7_residual_20261108/deps'
with (r/(tag+'.log')).open('x') as log:
 proc=subprocess.Popen(cmd,cwd=p.parent,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,PYTHONPATH=deps))
h=dict(pid=proc.pid,start_ticks=start_ticks(proc.pid),uid=os.getuid(),gpus=assigned,command=cmd,
       run_id={RUN.name!r}+'/'+tag,completion=str(r/tag/'EXIT.json'))
E.write(r/(tag+'_LAUNCH.json'),h)
print(json.dumps(h))
""")
    E.write(RUN / (folder + "_LAUNCH.json"), result)
    print(json.dumps(result), flush=True)


def handle(stage):
    tag = stage.upper()
    return tag, json.loads((RUN / (tag + "_LAUNCH.json")).read_text(encoding="utf-8"))


def startup(stage):
    tag, h = handle(stage)
    first = [x[1] for x in jobs(stage)][:len(h["gpus"])]
    result = remote(f"""
import json,sys
from pathlib import Path
p=Path({REMOTE!r});sys.path.insert(0,str(p.parent))
from {NAME}.op_direct.wait_exit import start_ticks,wait_exit
r=p/'runs'/{RUN.name!r};h={h!r}
events=[wait_exit(h['pid'],h['start_ticks'],r/('STARTED_'+j+'.json'),{RUN.name!r}+'/STARTED_'+j,7200) for j in {first!r}]
assert all(e.get('completion',{{}}).get('exit_code')==0 for e in events)
children=json.loads((r/{tag!r}/'CHILDREN.json').read_text())
for x in [h,*children]:
 proc=Path('/proc')/str(x['pid'])
 assert start_ticks(x['pid'])==x['start_ticks'] and proc.stat().st_uid==h['uid']
print(json.dumps(dict(events=[e.get('completion',{{}}) for e in events],verified=[h,*children])))
""")
    E.write(RUN / (tag + "_STARTUP.json"), result)
    print(json.dumps(result), flush=True)


def wait(stage):
    tag, h = handle(stage)
    identities = [j[1] for j in jobs(stage)]
    result = remote(f"""
import hashlib,json,sys,tarfile
from pathlib import Path
p=Path({REMOTE!r});sys.path.insert(0,str(p.parent))
from {NAME}.op_direct.wait_exit import wait_exit
r=p/'runs'/{RUN.name!r};h={h!r}
event=wait_exit(h['pid'],h['start_ticks'],h['completion'],h['run_id'],691200)
dest=r.parent/({RUN.name!r}+'_{tag}.tar.gz')
with tarfile.open(dest,'w:gz') as bundle:
 for folder in [r/{tag!r}]+[r/j for j in {identities!r}]:
  for x in sorted(folder.rglob('*')):
   if x.is_file() and (x.suffix in ('.json','.jsonl','.log') or x.name.startswith('events.out.tfevents.')):
    bundle.add(x,arcname=x.relative_to(r))
print(json.dumps(dict(event=event,path=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())))
""")
    E.write(RUN / (tag + "_RECOVERY.json"), result)
    dest = RUN / (tag + "_RECOVERY.tar.gz")
    subprocess.run([*SCP, HOST + ":" + result["path"], str(dest)], check=True)
    assert E.sha(dest) == result["sha256"]
    with tarfile.open(dest) as bundle:
        bundle.extractall(RUN, filter="data")
    print(json.dumps(result), flush=True)
    if result["event"].get("completion", {}).get("exit_code") != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("deploy", "launch", "startup", "wait"))
    parser.add_argument("--stage", choices=("pilot", "stageA", "stageB"), default="pilot")
    args = parser.parse_args()
    fn = globals()[args.action]
    fn(args.stage) if args.action != "deploy" else fn()
