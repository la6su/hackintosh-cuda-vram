import os
if os.getenv("ALLOW_GPU_TESTS") != "1":
    raise SystemExit("GPU test disabled. Read RESULTS.md before opting in.")
from pathlib import Path
import subprocess as sp, socket, os, time, json, urllib.request, datetime, re, sys
root=Path(__file__).resolve().parents[1]
os.chdir(root)
tag=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
log=root/'logs'/(tag+'-server.log')
def memory():
    out=sp.check_output(['../build/budget'],stderr=sp.DEVNULL,text=True)
    return int(re.search(r'heap0 .*?budget=(\d+)',out)[1])
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
def api(path,body=None):
    req=urllib.request.Request('http://127.0.0.1:%s'%port+path,data=json.dumps(body).encode() if body else None,headers={'Content-Type':'application/json'})
    return client.open(req,timeout=120 if body else 2)
def run():
    for _ in range(360):
        if proc.poll() is not None: raise RuntimeError('server exited')
        try:
            with api('/health') as r:
                if r.status==200: break
        except OSError: pass
        time.sleep(.5)
    else: raise TimeoutError('server not ready')
    print('ready budget', memory())
    text=log.read_text(errors='replace')
    assert all(s in text for s in ['device-only VRAM','offloaded 41/41','Qwengine DeviceContext','argmax launched'])
    with api('/v1/models') as r:
        m=json.load(r)['data'][0]['id'];print(m);assert m=='qwen3-14b-q6'
    for q,correct in [('Чему равно 19 × 23? Ответь только числом.','437'),('Выведи ровно это слово без кавычек и точки: берёза','берёза'),('Return valid JSON only, object with key sum and numeric value equal to 17+25.',{'sum':42})]:
        body=dict(model=m,messages=[dict(role='user',content=q)],max_tokens=48,temperature=0)
        with api('/v1/chat/completions',body) as r:
            res=json.load(r);a=res['choices'][0]['message']['content'].strip();print(a,res['usage'])
            assert (json.loads(a) if isinstance(correct,dict) else a)==correct
    body.update(stream=True,max_tokens=128,messages=[dict(role='user',content='Напиши пять практических советов для начинающего фотографа. Объясни каждый совет в двух предложениях.')])
    parts=[]; done=False
    with api('/v1/chat/completions',body) as r:
        for line in r:
            if not line.startswith(b'data:'): continue
            data=line[5:].strip()
            if data==b'[DONE]':done=True;break
            for choice in json.loads(data)['choices']:parts.append(choice['delta'].get('content') or '')
    print('SSE',''.join(parts))
    assert done and len(''.join(parts))>100
    print('PASS')
print(log,flush=True)
before=memory()
assert before>=13200,('GPU busy',before)
print('idle budget', before)
with log.open('xb') as f:
    proc=sp.Popen([root/'start.sh'],env=dict(os.environ,PORT=str(port),QWE_VERIFY_ARGMAX='1'),stdout=f,stderr=sp.STDOUT)
    try: run()
    finally:
        if proc.poll() is None: proc.terminate()
        try: proc.wait(timeout=20)
        except sp.TimeoutExpired: proc.kill();proc.wait()
        time.sleep(2);print('exit',proc.returncode,'final budget',memory())
        print(log.read_text(errors='replace')[-1250:])
