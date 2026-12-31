"""Single-GPU native-slot isolation and retained-prefix HTTP acceptance; not a long-context quality comparison."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,os,subprocess,sys,time,urllib.request,urllib.error
ap=argparse.ArgumentParser(description=__doc__)
for name in ('source','worker','model','tokenizer','out'):ap.add_argument('--'+name,type=Path,required=True)
ap.add_argument('--gpu',required=True)
ap.add_argument('--port',type=int,default=18287)
ap.add_argument('--lanes',type=int,choices=range(2,9),default=2)
ap.add_argument('--block-tokens',type=int,choices=(32,64),default=64)
ap.add_argument('--host-mib',type=int,default=256)
ap.add_argument('--retained-sessions',type=int,choices=range(1,17),
                help='histories to retain while follow-up requests publish their own checkpoints')
ap.add_argument('--mtp-drafts',type=int,choices=range(8))
ap.add_argument('--dflash2',type=Path,help='Qwen4 DFlash2 safetensors file for native CUDA slot verification')
ap.add_argument('--batch-mtp-cap',type=int,choices=range(9))
ap.add_argument('--draft-vocab-file',help='Qwen4 token IDs, or en-cjk for the bundled vocabulary')
ap.add_argument('--batch-mtp',action='store_true',help='check Qwen4 slot drafts, KV transfers and retained prefixes')
ap.add_argument('--kv-type',choices=('f16','q8_0','int8','int8k','nvfp4'))
ap.add_argument('--q8',action='store_true');a=ap.parse_args()
if a.mtp_drafts is None:a.mtp_drafts=5 if a.dflash2 else 2
if a.dflash2:
 if a.batch_mtp or not a.mtp_drafts or a.draft_vocab_file or a.kv_type not in (None,'q8_0'):
  ap.error('--dflash2 requires Q8_0 and 1..7 drafts without batch MTP or a draft vocabulary override')
 a.kv_type='q8_0'
elif a.mtp_drafts>3:ap.error('embedded MTP supports up to 3 drafts')
a.model = a.model.absolute()
for name in ("source", "worker", "tokenizer", "out"):
    setattr(a, name, getattr(a, name).resolve())
out=a.out;out.mkdir(parents=True,exist_ok=True)
# The two request waves may overlap in the prefix pool before an older conversation is read.
retained=a.retained_sessions or (2*a.lanes if a.batch_mtp or a.dflash2 else max(4,a.lanes+1))
# With transfer verification each admission can take several decode steps.
# Let the first DFlash2 lane survive admission of all seven later requests.
first_limit=(256 if a.dflash2 else 128) if a.lanes==8 else 64
port=a.port;base=f'http://127.0.0.1:{port}';source=a.source
cmd=[sys.executable,str(Path(__file__).with_name('server.py')),'--source',str(source),'--worker',str(a.worker),
 '--model',str(a.model),'--tokenizer',str(a.tokenizer),
 '--gpu',a.gpu,'--port',str(port),'--kvmem-block-tokens',str(a.block_tokens),'--context','8192','--budget','512','--reserve','512',
 '--log',str(out/'native.log'),'--host-mib',str(a.host_mib),'--prefill','128','--max-tokens',str(first_limit),'--concurrency',str(a.lanes),'--retained-sessions',str(retained),
 '--mtp-drafts',str(a.mtp_drafts),'--kv-type',a.kv_type or ('q8_0' if a.q8 else 'f16'),'--','--threads','8','--stage-mib','256','--tail-skip','0','--expert-swaps','0','--kvmem-verify-transfers']
# Verify-transfers belongs to native diagnostics; the wrapper intentionally owns all --kvmem-* flags.
cmd.remove('--kvmem-verify-transfers')
if a.batch_mtp_cap is not None:
 if not a.batch_mtp or a.batch_mtp_cap>a.lanes:ap.error('--batch-mtp-cap requires --batch-mtp and cannot exceed --lanes')
 cmd[cmd.index('--'):cmd.index('--')]=['--batch-mtp-cap',str(a.batch_mtp_cap)]
if a.draft_vocab_file:
 cmd[cmd.index('--'):cmd.index('--')]=['--draft-vocab-file',a.draft_vocab_file]
if a.batch_mtp:
 if not a.mtp_drafts or (a.kv_type or ('q8_0' if a.q8 else 'f16')) not in ('q8_0','nvfp4'):
  ap.error('--batch-mtp requires --kv-type q8_0 or nvfp4 and nonzero --mtp-drafts')
 cmd[cmd.index('--'):cmd.index('--')]=['--batch-mtp','--verify-transfers','--thinking-mode','off']
if a.dflash2:
 cmd[cmd.index('--'):cmd.index('--')]=['--draft-method','dflash2','--draft-model',str(a.dflash2.resolve()),
                                      '--verify-transfers','--thinking-mode','off']
env=dict(os.environ,KVMEM_POLY_SESSION_METRICS='1',KVMEM_POLY_PROFILE='1')
if a.dflash2:env['KVMEM_POLY_BATCH_DF2_METRICS']='1'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def req(path,payload=None,timeout=300):
 data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode('utf-8')
 with opener.open(urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json'}),timeout=timeout) as r:return json.load(r)
result={'status':'running','command':cmd,'gpu_uuid':a.gpu,'lanes':a.lanes,'requests':[]}
log=(out/'server.log').open('w',encoding='utf-8');p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=0x08000000)
try:
 deadline=time.monotonic()+180
 while True:
  if p.poll() is not None:raise RuntimeError('frontend exited '+str(p.returncode))
  try:req('/health',timeout=1);break
  except (OSError,urllib.error.URLError):
   if time.monotonic()>deadline:raise RuntimeError('health timeout')
   time.sleep(.25)
 result['props']=req('/props');assert result['props']['kvmem']['max_active_requests']==a.lanes,result['props']
 assert result['props']['kvmem']['kv_type']==(a.kv_type or ('q8_0' if a.q8 else 'f16')),result['props']
 if a.batch_mtp:
  assert result['props']['kvmem']['batch_mtp'] is True,result['props']
 if a.dflash2:
  cfg=result['props']['kvmem']
  assert cfg['batch_dflash2'] is True and cfg['dflash2'] is True,cfg
  assert not any(cfg[key] for key in ('mtp','solo_mtp','batch_mtp','mtp_drafts')),cfg
  assert cfg['dflash2_drafts']==a.mtp_drafts,cfg
 model=req('/v1/models')['data'][0]['id']
 labels=[f'LANE-{i}-KEY-{7319+i}' for i in range(a.lanes)]
 bodies=[]
 for i,label in enumerate(labels):
  # Use distinct, meaningful prompts. Repeated filler can trigger Qwen4's injection detector.
  items=', '.join(f'{n+i+1} {item}' for n,item in enumerate(
      ('pens','folders','pencils','rulers','erasers','markers','notebooks','stamps','envelopes','clips','cards','pads')[:5+i]))
  text=(f'I am packing 60 identical boxes of office supplies for warehouse {i+1}. Each box contains {items}. '
        f'The shipping label assigned to this order is {label}. Print a packing checklist with one line for '
        f'each box, numbered 1 to 60. Each line should be the assigned label followed by a space and the box number. '
        'Start with the first line, no introduction.')
  bodies.append({'model':model,'messages':[{'role':'user','content':text}], 'temperature':0,'max_tokens':first_limit,'chat_template_kwargs':{'enable_thinking':False}})
 peak=0
 with ThreadPoolExecutor(max_workers=a.lanes) as pool:
  futures=[pool.submit(req,'/v1/chat/completions',b) for b in bodies]
  while any(not f.done() for f in futures):
   states=req('/slots',timeout=10);peak=max(peak,sum(bool(s.get('is_processing')) for s in states));time.sleep(.04)
  responses=[f.result() for f in futures]
 result['peak_active']=peak
 for i,(body,response,label) in enumerate(zip(bodies,responses,labels)):
  text=response['choices'][0]['message']['content'];result['requests'].append({'request':body,'response':response})
  if a.batch_mtp or a.dflash2:
   timing=response['timings']
   # A late request can spend its entire life in the 7/8-slot anchor-only bucket.
   offered=timing.get('draft_n',0)
   if not (a.dflash2 and a.lanes>=7):assert offered>0,timing
   assert 0<=timing.get('draft_n_accepted',0)<=offered,timing
  assert label in text,(label,response)
  if a.dflash2:assert text.strip().startswith(label+' 1'),response
  assert not any(other in text for other in labels if other!=label),response
 assert peak==a.lanes,('not all native slots overlapped',peak,a.lanes)
 follows=[]
 for body,response in zip(bodies,responses):
  follows.append({**body,'max_tokens':24,'messages':body['messages']+[{'role':'assistant','content':response['choices'][0]['message']['content']},{'role':'user','content':'Reply only with your assigned label.'}]})
 with ThreadPoolExecutor(max_workers=a.lanes) as pool: second=list(pool.map(lambda b:req('/v1/chat/completions',b),follows))
 for label,body,response in zip(labels,follows,second):
  result['requests'].append({'request':body,'response':response});assert label in response['choices'][0]['message']['content'],response
  assert not any(other in response['choices'][0]['message']['content'] for other in labels if other!=label),response
  if a.dflash2:assert response['choices'][0]['message']['content'].strip()==label,response
  assert response['usage']['prompt_tokens_details']['cached_tokens']>0,response
 if a.dflash2:
  # Count native verification steps, not only HTTP requests queued together.
  events=[line.split() for line in (out/'native.log').read_text(encoding='utf-8',errors='replace').splitlines()
          if line.startswith('KVMEM_DF2 slots=')]
  result['native_peak']=max((int(fields[1].split('=')[1]) for fields in events),default=0)
  assert result['native_peak']==a.lanes,('native DFlash2 slots did not overlap',result['native_peak'],a.lanes)
  result['native_full_steps']=sum(int(fields[1].split('=')[1])==a.lanes for fields in events)
  widths=[(int(f[1].split('=')[1]),int(f[2].split('=')[1])) for f in events]
  result['native_draft_peak']=max((n for n,w in widths if w>0),default=0)
  result['anchor_only_steps']=sum(w==0 for n,w in widths)
  result['first_wave_offered']=[r['timings'].get('draft_n',0) for r in responses]
  assert result['native_draft_peak']>=2 and any(result['first_wave_offered']),widths
  if not result['anchor_only_steps']:assert all(result['first_wave_offered']),result['first_wave_offered']
  for fields in events:
   slots,width,kept=[int(field.split('=')[1]) for field in fields[1:4]]
   assert 1<=slots<=a.lanes and 0<=width<=a.mtp_drafts,fields
   assert slots<=kept<=slots*(1+width)<=31,fields
 result['metrics']=req('/metrics');result['status']='pass'
 print(json.dumps({'status':'pass','lanes':a.lanes,'peak_active':peak,'cached':[r['usage']['prompt_tokens_details']['cached_tokens'] for r in second]}),flush=True)
except Exception as e:
 result.update(status='fail',error=str(e));raise
finally:
 subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True)
 p.wait(timeout=30);log.close();(out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
