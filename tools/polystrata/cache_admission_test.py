"""Native accepted-history admission regression; run on a dedicated free GPU.

Uses valid token IDs and the native GEN protocol to control exact token lengths.
It measures cache correctness, not answer quality. Requires an existing Qwen
MoE/Gemma model supported by the pinned PolyStrata worker; downloads nothing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

from qualify import Worker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--gpu',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--minimum',type=int,choices=(0,4096),default=4096)
    parser.add_argument('--mtp-drafts',type=int,choices=range(4),default=0)
    parser.add_argument('--long',action='store_true')
    parser.add_argument('--batch-only',action='store_true')
    parser.add_argument('--decode-oom-only',action='store_true',help='Inject one decode KV failure and retry in the same worker')
    parser.add_argument('--prefill-oom-only',action='store_true',help='Fail a prompt read after a periodic checkpoint and retry without shared history')
    batch_case=parser.add_mutually_exclusive_group()
    batch_case.add_argument('--pressure-host-mib',type=int,
        help='With --batch-only, fit one Qwen4 state plus KV but not two (144 MiB for Qwen4-35B Q8_0 KV)')
    batch_case.add_argument('--resident-overlap',action='store_true',
        help='With --batch-only, edit two independently retained resident inputs after overlapping decode')
    parser.add_argument('--mtp-only',action='store_true',help='Require real MTP verification on longer outputs')
    args=parser.parse_args()
    if (args.decode_oom_only or args.prefill_oom_only) and sum((
            args.decode_oom_only,args.prefill_oom_only,args.batch_only,args.mtp_only,args.long))!=1:
        parser.error('KV exhaustion tests require a standalone run')
    if args.mtp_only and (not args.mtp_drafts or args.minimum!=4096 or args.batch_only):
        parser.error('--mtp-only requires --mtp-drafts > 0, --minimum 4096 and no --batch-only')
    if args.pressure_host_mib is not None or args.resident_overlap:
        if not args.batch_only or args.minimum!=4096 or args.mtp_drafts:
            parser.error('resident batch cases require --batch-only, --minimum 4096 and --mtp-drafts 0')
        if args.pressure_host_mib is not None and args.pressure_host_mib<=0:
            parser.error('--pressure-host-mib must be positive')
    args.out.mkdir(parents=True,exist_ok=False)
    config=argparse.Namespace(worker=args.worker.resolve(),model=args.model.resolve(),gpu=args.gpu,
        scenario='admission',context=131072,threads=8,batch=512,stage=512,swaps=64,
        whole=True,no_graphs=False,mode='kvmem',budget=4096,reserve=1024,host_mib=16384,
        sink=64,recent=64,aggregation='mean',verify=True,lrfu=False,history_reuse=True,
        sessions=2,session_metrics=True,fault=None,profile=False,mtp_drafts=args.mtp_drafts,
        cache_min_tokens=args.minimum,vram_reserve_mib=512,kv_type='q8_0')
    config.batch_slots=2 if args.batch_only else 0
    config.ignore_eos=args.mtp_only or (args.batch_only and args.mtp_drafts>0) or args.resident_overlap or args.pressure_host_mib is not None
    if args.pressure_host_mib is not None:config.host_mib=args.pressure_host_mib
    if args.resident_overlap:config.sessions=3
    if args.decode_oom_only:
        config.budget=8192
        config.batch_slots=2
        config.ignore_eos=True
        config.fault='mtp_keep_kv_full' if args.mtp_drafts else 'decode_kv_full'
    if args.prefill_oom_only:
        config.budget=24576
        config.reserve=4096
        config.sessions=1
        config.batch_slots=2
        config.ignore_eos=True
        config.fault='prefill_kv_full'
        os.environ['KVMEM_POLY_PREFILL_CHECKPOINT_INTERVAL']='16384'
    elastic=config.batch_slots>0 and os.environ.get('STRATA_KVMEM_ELASTIC_SLOTS')=='1'
    if elastic:config.whole=False
    log=args.out/'native.log';worker=None;checks=[]
    report=dict(status='running',minimum=args.minimum,checks=checks,
        worker_sha256=hashlib.sha256(args.worker.read_bytes()).hexdigest())
    def save(): (args.out/'result.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    def tokens(n,tag):return [100+tag]+[256+tag]*(n-2)+[32]
    def run(label,ids,count=1,stop_after=None):
        response=worker.request(ids,(max(0,len(ids)-16),len(ids)),count,stop_after=stop_after)
        text=log.read_text(encoding='utf-8',errors='replace')
        metrics={}
        for marker in ('KVMEM_SESSIONS','KVMEM_CACHE_ADMISSION'):
            lines=re.findall(r'^'+marker+r' (.*)$',text,re.M)
            if lines:metrics.update({k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',lines[-1])})
        row=dict(label=label,input_tokens=len(ids),response=response,metrics=metrics)
        checks.append(row);save();print(json.dumps(dict(label=label,input_tokens=len(ids),
            resume=response.get('resume'),finish=response.get('finish'),metrics=metrics)),flush=True)
        assert 'error' not in response,response
        return row
    try:
        worker=Worker(config,log);report.update(command=worker.command,info=worker.info);save()
        if args.prefill_oom_only:
            prompt=tokens(24576,101)
            failed=worker.request(prompt,(24560,24576),8)
            assert failed.get('error')=='ERR injected KVMem prefill KV exhaustion',failed
            text=log.read_text(encoding='utf-8',errors='replace')
            saved=re.findall(r'^KVMEM_PREFILL_CHECKPOINT frontier=(\d+) ',text,re.M)
            recovered=re.search(r'^KVMEM_PREFILL_RECOVER frontier=(\d+) prev_frontier=(\d+)',text,re.M)
            assert saved and recovered and recovered[1]==saved[-1],(saved,recovered)
            frontier=int(recovered[1])
            assert 16384<=frontier<=int(recovered[2])<len(prompt)
            report['recovered_frontier']=frontier
            retry=run('retry_after_prefill_oom',prompt,8)['response']
            assert retry['resume']==frontier and retry['read_tokens']==len(prompt)-frontier,retry
            assert retry['finish']=='length' and len(retry['tokens'])==8,retry
            report['status']='PASS'
            return
        if args.decode_oom_only:
            prompt=tokens(7500,100)
            # Allow adaptive drafting to start, but never count an ordinary
            # eval commit as coverage of a speculative keep.
            failed=worker.request(prompt,(7484,7500),64 if args.mtp_drafts else 8)
            stage='MTP keep' if args.mtp_drafts else 'eval'
            report['injected_error']=failed.get('error')
            assert failed.get('error')==f'ERR injected KVMem {stage} KV exhaustion',failed
            retry=run('retry_after_decode_oom',prompt,8)['response']
            assert retry['finish']=='length' and len(retry['tokens'])==8,retry
            assert retry['resume']==7484 and retry['read_tokens']==16,retry
            # The latest sealed image can be newer than the retry's query boundary.
            recovered=re.search(r'^KVMEM_DECODE_RECOVER frontier=(\d+) prev_frontier=(\d+)',
                                log.read_text(encoding='utf-8',errors='replace'),re.M)
            assert recovered and retry['resume']<=int(recovered[1])<=int(recovered[2])
            report['recovered_frontier']=int(recovered[1])
            report['status']='PASS'
            return
        if args.mtp_only:
            # One-token fixtures do not exercise the native adaptive drafter.
            # Keep EOS out of these bounded output fixtures, and prove that
            # verification actually offered and accepted draft tokens.
            parent=tokens(6000,31);run('mtp_long_parent',parent,64)
            saved=run('mtp_short_decode',tokens(256,32),64)
            assert saved['metrics']['cache_candidate_tokens']<4096,saved
            run('mtp_another_short',tokens(64,33),32)
            restored=run('mtp_parent_after_short',parent+[41]*32)
            assert restored['response']['resume']>=5999,restored
            assert restored['metrics']['evictions']==saved['metrics']['evictions'],restored
            document=tokens(4080,34)
            crossing=run('mtp_output_crosses_boundary',document,64)
            assert len(crossing['response']['tokens'])==64,crossing
            frontier=crossing['metrics']['cache_candidate_tokens']
            assert 4096<=frontier<=4080+64,crossing
            run('mtp_park_crossing',tokens(64,35))
            restored=run('mtp_restore_crossing',document+[44]*32)
            assert restored['response']['resume']>=4079,restored
            totals={key:sum(row['response'].get(key,0) for row in checks)
                    for key in ('draft_offered','draft_accepted')}
            report['speculative_totals']=totals
            assert totals['draft_offered']>0 and totals['draft_accepted']>0,totals
            report['status']='PASS'
            return
        if args.batch_only:
            assert args.minimum==4096, 'batch regression requires --minimum 4096'
            if elastic:
                # Check before any batch request can release pre-mapped pages.
                startup=re.search(r'^KVMEM_ELASTIC_SLOTS startup all_cached=([01]) mapped_bytes=(\d+)',
                                  log.read_text(encoding='utf-8',errors='replace'),re.M)
                assert startup, 'missing initial batch KV metrics'
                report['all_experts_cached']=startup[1]=='1'
                assert startup[2]=='0',startup[0]
            def batch(requests,fail_slot=None):
                pending=set();events=[]
                for slot,ids,count in requests:
                    pending.add(slot)
                    worker.process.stdin.write(f"BGEN {slot} {count} query_begin={len(ids)-16} query_end={len(ids)} temperature=0 {','.join(map(str,ids))}\n")
                    worker.process.stdin.flush()
                admitted=set()
                while pending or len(admitted)<len(requests):
                    line=worker.take();events.append(line)
                    if line.startswith('ERR '):
                        assert fail_slot is not None and line=='ERR injected KVMem slot admission failure',line
                        assert fail_slot not in admitted and pending=={0,fail_slot},events
                        admitted.add(fail_slot);pending.remove(fail_slot)
                        continue
                    if line.startswith('BADM '):
                        fields=line.split();slot=int(fields[1]);admitted.add(slot)
                        if fields[2]=='0':pending.discard(slot)
                    elif line.startswith('BDONE '):
                        fields=line.split();assert fields[3]!='error',line;pending.discard(int(fields[1]))
                checks.append(dict(label='batch_protocol',events=events));save()
                return events
            if args.pressure_host_mib is not None:
                # The last emitted token is pending. Include the actual output
                # so the endpoint remains a valid choice for the next turn.
                for size,expected in ((4097,4100),(4301,4285)):
                    ids=tokens(size,size%17)
                    events=batch([(0,ids,4)])
                    output=[int(s.split()[-1]) for s in events if s.startswith(('T ','BT 0 '))]
                    assert len(output)==4 and 'BADM 0 1' in events,events
                    row=run(f'pressure_append_{size}',ids+output+[41]*32)
                    assert row['response']['resume']==expected,row
                assert 'KVMEM_CHECKPOINT optional capture skipped: Host state capacity' in log.read_text(
                    encoding='utf-8',errors='replace'), 'host limit did not exercise checkpoint pressure'
                report['status']='PASS'
                return
            if args.resident_overlap:
                first,second=tokens(4301,55),tokens(4411,56)
                events=batch([(0,first,256),(1,second,48)])
                assert 'BADM 0 1' in events and 'BADM 1 1' in events,events
                assert events.index('BADM 1 1') < next(i for i,s in enumerate(events)
                    if s.startswith('BDONE 0 ')), 'slots did not overlap'
                for slot,ids in enumerate((first,second)):
                    row=run(f'batch_edit_{slot}',ids[:-16]+[45+slot]*16)
                    assert row['response']['resume']==len(ids)-16,row
                report['status']='PASS'
                return
            parent=tokens(6000,1);run('batch_parent',parent)
            saved=run('park_batch_parent',tokens(64,2))
            batch([(0,tokens(64,3),32),(1,tokens(96,4),32)])
            restored=run('parent_after_two_short_slots',parent+[41]*32)
            assert restored['response']['resume']>=5999,restored
            assert restored['metrics']['evictions']==saved['metrics']['evictions'],restored
            document=tokens(4095,21)
            batch([(0,document,3)])
            run('switch_after_batch_crossing',tokens(64,22))
            restored=run('restore_batch_crossing',document+[44]*32)
            assert restored['response']['resume']>=4094,restored
            if args.mtp_drafts:
                # Move a compacted prompt into a batch slot. Losing the draft
                # cursor would zero a logical gap larger than the physical KV.
                document=tokens(16384,27)
                assert len(document)>config.budget+config.reserve
                events=batch([(0,document,8)])
                assert 'BADM 0 1' in events,events
                assert any(line.startswith('BDONE 0 8 length ') for line in events),events
                assert sum(line.startswith('BT 0 ') for line in events)==7,events
            if elastic:
                single=batch([(1,tokens(96,23),1)])
                assert 'BADM 1 0' in single,single
                text=log.read_text(encoding='utf-8',errors='replace')
                assert 'KVMEM_ELASTIC_SLOTS slots=2 primary=grow' in text
                if args.mtp_drafts or os.environ.get('KVMEM_POLY_DIRECT_SLOTS')!='1':
                    assert 'KVMEM_ELASTIC_SLOTS slot=2 skipped=1 mapped_bytes=0' in text
                releases=re.findall(r'^KVMEM_ELASTIC_SLOTS slot=(\d+) released_bytes=(\d+) mapped_bytes=(\d+)',text,re.M)
                assert {s for s,size,_ in releases if int(size)>0}=={'1','2'},releases
                assert sum(s=='1' and int(size)>0 for s,size,_ in releases)>=2,releases
                assert releases[-1][2]=='0',releases
                report['slot_releases']=releases
                worker.close();worker=None
                # Exercise the primary-to-slot handoff, even when direct prefill is enabled.
                os.environ['KVMEM_POLY_DIRECT_SLOTS']='0'
                config.fault='slot_admission'
                config.ignore_eos=True
                log=args.out/'admission-fault.log'
                worker=Worker(config,log)
                events=batch([(0,tokens(64,24),64),(1,tokens(96,25),32)],fail_slot=1)
                failure=events.index('ERR injected KVMem slot admission failure')
                assert 'BADM 0 1' in events[:failure],events
                assert any(line.startswith('BT 0 ') for line in events[failure:]),events
                assert any(line.startswith('BDONE 0 64 length ') for line in events[failure:]),events
                run('after_failed_admission',tokens(64,26))
            report['status']='PASS'
            return
        # Cold, fully resident input. The last 16 tokens are the query, and
        # its start deliberately falls between prefill batch boundaries.
        resident=tokens(4301,51)
        boundary=len(resident)-16
        cold=run('resident_cold',resident)
        assert cold['response']['resume']==0,cold
        edited=resident[:boundary]+[42]*16
        for label,ids in [('resident_edit',edited),('resident_retry',edited)]:
            row=run(label,ids)
            assert row['response']['resume']==boundary,row
        if args.minimum:
            run('resident_short_switch',tokens(64,52))
            row=run('resident_return',resident)
            assert row['response']['resume']==boundary,row
        parent=tokens(6000,1);run('long_parent',parent)
        short=run('short_switch',tokens(64,2))
        retained=short['metrics']['parked']
        evictions=short['metrics']['evictions']
        run('another_short',tokens(96,3))
        restored=run('long_after_short',parent+[41]*32)
        if args.minimum:
            assert retained==1 and restored['response']['resume']>=5999,restored
            assert restored['metrics']['evictions']==evictions,restored
            # Below minimum live state still supports direct accepted continuation.
            small=tokens(256,4);run('short_live',small)
            live=run('short_live_continuation',small+[42]*32)
            assert live['response']['resume']>=256,live
            before=live['metrics']['evictions']
            run('below_boundary',tokens(4095,5))
            after=run('switch_below_boundary',tokens(64,6))
            assert after['metrics']['evictions']==before,after
            for size,tag in ((4096,7),(4097,8)):
                document=tokens(size,tag);run(f'boundary_{size}',document)
                run(f'park_{size}',tokens(64,tag+10))
                reused=run(f'reuse_{size}',document+[43]*32)
                assert reused['response']['resume']>=size-1,reused
            document=tokens(4095,21);run('output_crosses_boundary',document,3)
            run('park_crossing',tokens(64,22))
            reused=run('restore_crossing',document+[44]*32)
            assert reused['response']['resume']>0,reused
            run('short_large_maximum_cancel',tokens(64,23),4096,stop_after=1)
            again=run('parent_after_cancel',document+[45]*32)
            assert again['response']['resume']>0,again
            if args.long:
                history=tokens(100000,24);run('100k_parent',history)
                run('short_after_100k',tokens(64,25))
                follow=run('100k_plus_30',history+[46]*30)
                assert follow['response']['resume']>=99999,follow
            assert checks[-1]['metrics']['cache_below_minimum']>0
        else:
            assert restored['response']['resume']==0,restored
            assert restored['metrics']['evictions']>evictions,restored
        report['status']='PASS'
    except Exception as error:
        report.update(status='FAIL',error=str(error));raise
    finally:
        if worker:worker.close()
        save()


if __name__=='__main__':main()
