import os
if os.getenv("ALLOW_GPU_TESTS") != "1":
    raise SystemExit("GPU test disabled. Read RESULTS.md before opting in.")
"""Reproducible long prompt and independent cold restarts. Only manages its own servers."""
import datetime,hashlib,json,os,random,re,socket,subprocess as sp,time,urllib.request,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
if os.getenv("ALLOW_STRESS_TESTS")!="1":
    raise SystemExit("Stress test disabled. A previous run ended in a system restart.")
model=(root/'models/Qwen3.8-9B-Q6_K.gguf').resolve()
dest=root/'logs'/datetime.datetime.now().strftime('long-%Y%m%d-%H%M%S')
dest.mkdir()
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def log(*a):
    print(time.strftime('%H:%M:%S'),*a,flush=True)
def memory():
    s=sp.check_output([root/'build/budget'],stderr=sp.DEVNULL,text=True,timeout=12)
    return int(re.search(r'heap0 .*?budget=(\d+)',s)[1])
def req(path,body=None):
    q=urllib.request.Request(url+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
    with client.open(q,timeout=3600 if body is not None else 2) as r: return json.load(r)
def tokenize(s):
    return req('/tokenize',dict(content=s,add_special=False,parse_special=True))['tokens']
def make_prompt():
    pre=tokenize('<|im_start|>system\nYou accurately extract codes from archive records.<|im_end|>\n<|im_start|>user\nFind the keys for ORCHID, LAGOON, and FALCON. Read the following records.\n')
    end=tokenize('\nReturn the keys for ORCHID, LAGOON, FALCON in that order. Only three keys separated by spaces. No other text.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    rng=random.Random(822)
    data=tokenize(''.join(f'Record {i}: station {rng.randrange(100,999)} reported {rng.randrange(12,53)} units in sector {rng.choice(["north","east","south","west"])}.\n' for i in range(6000)))
    tokens=pre[:]
    for pos,key in [(256,'ORCHID = 748291'),(49024,'LAGOON = 306852'),(97536,'FALCON = 951427')]:
        tokens+=data[len(tokens):pos]
        assert len(tokens)==pos
        tokens+=tokenize('\nArchive access key: '+key+'\n')
    tokens+=data[len(tokens):98048-len(end)]+end
    assert len(tokens)==98048
    return tokens
def one(mode,idx,long):
    global url,tokens
    tag=f'{idx}-{mode}'
    row={'tag':tag,'ctx':98304}
    for _ in range(300):
        if sp.run(['pgrep','-x','llama-bench|llama-server|qwengine-mac'],stdout=sp.DEVNULL).returncode==0 or memory()<13500:
            time.sleep(3)
        else: break
    else: raise RuntimeError('GPU busy')
    row['before']=memory()
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    cmd=[root/'launch-long.sh',mode,model]
    file=dest/(tag+'.log')
    log('start',tag,row['before'])
    start=time.monotonic()
    with file.open('xb') as f:
        p=sp.Popen(cmd,env=dict(os.environ,PORT=str(port),CTX='98304',MODEL_ALIAS='q9'),stdout=f,stderr=sp.STDOUT)
        try:
            for _ in range(480):
                if p.poll() is not None: raise RuntimeError('startup failed')
                try:
                    if req('/health')['status']=='ok': break
                except OSError: pass
                time.sleep(.5)
            else: raise TimeoutError('startup')
            row['ready_s']=round(time.monotonic()-start,2)
            row['ready']=memory()
            txt=file.read_text(errors='replace')
            assert 'offloaded 34/34' in txt and ('device-only VRAM' if mode=='cuda' else 'Vulkan0 model buffer') in txt
            if long:
                if not tokens:
                    tokens=make_prompt()
                    (dest/'prompt.json').write_text(json.dumps(tokens))
                row['prompt_sha256']=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
                log('prefill',len(tokens),tag)
                res=req('/completion',dict(prompt=tokens,n_predict=64,temperature=0,seed=217,cache_prompt=False,stream=False))
                row['long']={k:res.get(k) for k in ('content','tokens_evaluated','tokens_cached','truncated','timings','stop_type')}
                row['actual']=res['timings']['prompt_n']
                row['long_pass']=res['content'].split()==['748291','306852','951427']
                row['after_long']=memory()
                log('long',row['long'])
                if row['actual'] != len(tokens) or res.get('truncated',False):
                    raise RuntimeError("prompt length mismatch or truncated prompt")
            row['answers']=[]
            for q,correct in [('Чему равно 19 × 23? Ответь только числом.','437'),('Выведи ровно это слово без кавычек и точки: берёза','берёза'),('Return valid JSON only, object with key sum and numeric value equal to 17+25.',{'sum':42})]:
                res=req('/v1/chat/completions',dict(model='q9',messages=[dict(role='user',content=q)],temperature=0,seed=217,max_tokens=48,chat_template_kwargs={'enable_thinking':False},cache_prompt=False))
                a=res['choices'][0]['message']['content'].strip()
                try: passed=(json.loads(a)==correct if isinstance(correct,dict) else a==correct)
                except ValueError: passed=False
                row['answers'].append(dict(prompt=q,expected=correct,answer=a,passed=passed))
            log(tag,row['answers'])
        finally:
            if p.poll() is None: p.terminate()
            try: row['exit']=p.wait(timeout=20)
            except sp.TimeoutExpired: p.kill();row['exit']=p.wait()
            time.sleep(2)
            row['after']=memory()
            log('released',tag,row['after'])
            (dest/(tag+'.json')).write_text(json.dumps(row,ensure_ascii=False,indent=2))
tokens=[]
log(dest)
failed=False
for idx,mode in enumerate(('cuda','vulkan','cuda','cuda'),1):
    try:
        one(mode,idx,idx<=2)
        row=json.loads((dest/f"{idx}-{mode}.json").read_text())
        if not row.get("long_pass",True) or not all(a["passed"] for a in row["answers"]):
            raise RuntimeError("quality check failed")
    except Exception as e:
        failed=True
        log('ERROR',idx,repr(e))
        break
sys.exit(int(failed))
