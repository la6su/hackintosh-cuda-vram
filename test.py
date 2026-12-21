import os
if os.getenv("ALLOW_GPU_TESTS") != "1":
    raise SystemExit("GPU test disabled. Read RESULTS.md before opting in.")
from pathlib import Path
import json, os, re, socket, subprocess as sp, sys, time, urllib.request, datetime
os.chdir(Path(__file__).resolve().parent / 'logs')
mode='cuda-vram'
model=Path('../models/Qwen3-14B-Q6_K.gguf').resolve()
largecache='--large-cache' in sys.argv
if largecache:
    model=model.with_name('Qwen3.8-9B-Q6_K.gguf')
else:
    assert model.stat().st_size==12121938304
ctx=os.environ.get('TEST_CTX','98304' if largecache else '4096')
alias='qwen-9b-q6' if largecache else 'qwen3-14b-q6'
if not ctx.isdecimal() or not 1 <= int(ctx) <= 98304: raise SystemExit("Invalid context")
if int(ctx)>16384 and os.getenv("ALLOW_STRESS_TESTS")!="1": raise SystemExit("Large cache disabled")
tag=datetime.datetime.now().strftime('%H%M%S')+'-'+mode+'-'+ctx
log=Path(tag+'.log')
report=Path(tag+'.txt')
def emit(*values):
    print(*values,flush=True)
    with report.open('a') as f: print(*values,file=f)
def memory(stage):
    out=sp.check_output(['../build/budget'],text=True,stderr=sp.DEVNULL,timeout=12)
    budget=int(re.search(r'heap0 .*?budget=(\d+)',out)[1])
    emit(stage,out.strip())
    return budget
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def request(path,obj=None):
    req=urllib.request.Request('http://127.0.0.1:%d'%port+path,data=json.dumps(obj).encode() if obj else None,headers={'Content-Type':'application/json'})
    return client.open(req,timeout=180 if obj else 2)
emit(model,tag)
initial=memory('idle')
with log.open('xb') as f:
    args=['../launch.sh',str(model)]
    p=sp.Popen(args,env=dict(os.environ,PORT=str(port),CTX=ctx,MODEL_ALIAS=alias),stdout=f,stderr=sp.STDOUT)
    try:
        for i in range(360):
            if p.poll() is not None:
                emit('server exit',p.returncode, log.read_text(errors='replace')[-1600:])
                sys.exit(1)
            try:
                with request('/health') as r:
                    if json.load(r)['status']=='ok': break
            except OSError: pass
            time.sleep(.5)
        else: raise TimeoutError('model load')
        text=log.read_text(errors='replace')
        off=re.search(r'offloaded (\d+)/(\d+) layers to GPU',text)
        if not off or off[1]!=off[2]: raise RuntimeError('offload incomplete')
        if 'nvk-cuda: device-only VRAM' not in text or 'CUDA0 model buffer' not in text: raise RuntimeError('wrong backend')
        emit(off[0])
        memory('ready')
        body=dict(model=alias,temperature=0,chat_template_kwargs={'enable_thinking':False},max_tokens=24,messages=[{'role':'user','content':'What is 19 + 23? Reply with just the number.'}])
        with request('/v1/chat/completions',body) as r:
            response=json.load(r)
        answer=response['choices'][0]['message']['content']
        emit('answer',answer)
        if answer.strip()!='42': raise ValueError('bad answer')
        body.update(stream=True,stream_options={'include_usage':True},max_tokens=128,messages=[{'role':'user','content':'Напиши пять практических советов для начинающего фотографа. Объясни каждый совет в двух предложениях.'}])
        tokens=[]; done=False; measured=False
        with request('/v1/chat/completions',body) as r:
            for line in r:
                if not line.startswith(b'data:'): continue
                data=line[5:].strip()
                if data==b'[DONE]': done=True; break
                msg=json.loads(data)
                for c in msg['choices']:
                    tokens.append(c['delta'].get('content') or '')
                if not measured and len(tokens)>=8:
                    free=memory('generating')
                    emit('difference MiB', initial-free)
                    measured=True
                if msg.get('timings'): emit(msg['timings'])
                if msg.get('usage'): emit(msg['usage'])
        emit(''.join(tokens))
        if not (done and measured and len(''.join(tokens))>80): raise RuntimeError('stream check')
        emit('PASS')
    finally:
        if p.poll() is None:
            p.terminate()
            try: p.wait(timeout=15)
            except sp.TimeoutExpired: p.kill(); p.wait()
        time.sleep(1)
        memory('stopped')
