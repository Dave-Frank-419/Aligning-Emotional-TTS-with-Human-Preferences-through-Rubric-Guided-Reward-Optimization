"""Join the author's signed numeric admission to the immutable common inputs. No training or inference."""
import argparse, csv, hashlib, json, os, re, shutil, struct, sys
from collections import Counter
from pathlib import Path, PurePosixPath

EMOTIONS=('neutral','angry','happy','sad','surprise')
COMMON='539db3516bdbabbd6038bd6d36a94a65bcef2a044d98c8791dd539179d6d994c'
FIRST='8e743f6b1219e880d9914f09b15827727c2b1e1fd43256e647ffb6527be59586'
GEN='8830a42cc131c43fcdf8170d39a40ed2c1409103025bb649c5da403d60681bca'
REQUESTS='101b4ed85cb4aa6b732de6817028ddce8aedf36f4cfb0aadec41ea522b86589b'
PARENT='685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef'
TRAINER='b0b7d67c6b80a2673910268e5f444eb70d47264e95ea8d3b82325260af767358'
INPUT_READER='e6838d1bb57248d098243fd3bf29f3e091548b3d2902031e40759975268b598d'
VARIANT=dict(steps=13500,save='1800,3600,5400,7200,9000,10800,12600,13500',state_every=100,pairs_per_step=20,slot_draw='all',monitor_times='0.02,0.05,0.1,0.2,0.5,0.8',val_max=4,min_free_gb=15.0)
NAMES={x+'.csv' for x in EMOTIONS}
def expect(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(p):return json.loads(p.read_bytes())
def put(p,d):
    with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def safe(base,relative):
    name=PurePosixPath(relative);expect(name.parts and relative==name.as_posix() and not name.is_absolute() and '..' not in name.parts and '\\' not in relative and ':' not in relative,'Unsafe relative path')
    path=base.joinpath(*name.parts);expect(path.resolve().is_relative_to(base.resolve()),'Path leaves root');return path
def copy_new(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    with source.open('rb') as a,dest.open('xb') as b:shutil.copyfileobj(a,b)
def roster(generator):
    g=js(generator/'bundle_receipt.json')
    expect(sha(generator/'bundle_receipt.json')==GEN and g['checkpoint_sha256']==PARENT and sha(generator/'requests.jsonl')==g['files']['requests.jsonl']==REQUESTS,'Wrong frozen pool')
    requests=[json.loads(line) for line in (generator/'requests.jsonl').read_bytes().splitlines()]
    result={r['id']:r for r in requests};expect(len(result)==len(requests)==17280,'Incomplete roster')
    return result
def validate(census,directed,decision,decision_hash,generator):
    c=js(census/'receipt.json');d=js(directed/'directed_table_receipt.json');a=js(decision)
    expect(sha(decision)==decision_hash==d['decision_sha256'] and a.get('author_confirms_pool') is True and isinstance(a.get('logbook_entry'),str) and bool(a['logbook_entry'].strip()),'Missing author approval for this exact input')
    expect(sha(census/'receipt.json')==a['census_sha256']==d['census_sha256'],'Wrong approved census')
    expect(set(d['files'])==NAMES and all(sha(directed/n)==v for n,v in d['files'].items()),'Changed directed table')
    expect('assigned_slots.csv' in c['outputs'] and all(sha(safe(census,n))==h for n,h in c['outputs'].items()),'Changed census presented to the author')
    source=Path(__file__).resolve().parent.parent
    expect(c.get('reader_sha256')==sha(source/'from_returned_tables.py') and d.get('script_sha256')==sha(source/'write_directed_tables.py'),'Changed reviewed admission reader')
    final_files={p.name:sha(p) for p in (directed/'final_census').iterdir() if p.is_file()}
    expect(final_files and d.get('final_census_sha256')==final_files,'Changed final census after the range decision')
    req=roster(generator)
    expect(d['request_sha256']==c['returned_evidence']['request_sha256']==REQUESTS and d['generation_replay_sha256']==c['returned_evidence']['generation_replay_sha256'],'Different generated pool')
    if a['range_rule']=='no_real_range_filter':allowed=set(req)
    else:
        expect(a['range_rule']=='registered_clip_verdicts','No author-approved range rule')
        path=safe(decision.parent,a['range_table'])
        expect(sha(path)==a['range_table_sha256'],'Wrong approved range decisions')
        rr=rows(path);expected_hash={r['id']:r['audio_sha256'] for r in rr}
        expect(expected_hash.keys()==req.keys() and len(rr)==len(req) and all(r['range_verdict'] in ('pass','fail','missing') and re.fullmatch('[a-f0-9]{64}',r['audio_sha256']) for r in rr),'Incomplete range decisions')
        allowed={r['id'] for r in rr if r['range_verdict']=='pass'}
    assigned=rows(census/'assigned_slots.csv')
    pairs={(r['first'],r['second']) for r in assigned}
    expect(len(pairs)==len(assigned)==34560 and Counter(r['split'] for r in assigned)=={'fit':28800,'monitor':5760},'Wrong assigned slots or repeated pair')
    expected={(r['first'],r['second']) for r in assigned if r['passed_before_real_range']=='True' and r['first'] in allowed and r['second'] in allowed}
    expect(all(r['passed_before_real_range'] in ('True','False') for r in assigned),'Invalid census boolean')
    seen=set();counts={};admitted=[];waves={};splits={k:sorted({r['text'] for r in req.values() if r['split']==v}) for k,v in [('train','fit'),('validation','monitor')]}
    expect(d['splits']==splits and not set(splits['train'])&set(splits['validation']),'Incorrect registered sentences')
    for emotion in EMOTIONS:
        count=Counter()
        for row in rows(directed/(emotion+'.csv')):
            win=row['winner'].removeprefix('long_waves/').removesuffix('.wav')
            lose=row['loser'].removeprefix('long_waves/').removesuffix('.wav')
            x,y=req[win],req[lose]
            first,second=(x,y) if x['role']=='a' else (y,x)
            canonical=(first['id'],second['id']);role='usual' if x['role']=='a' else 'alternate'
            expect(canonical in expected and (canonical,role) not in seen,'Unapproved or duplicate direction')
            expect(x['role']!=y['role'] and all(x[k]==y[k] for k in ('voice','sentence','emotion','text','prompt','vector','duration_frames','prompt_cut_frames','emotion_reference','split')),'Incompatible requests')
            split='train' if x['split']=='fit' else 'val'
            slot=f"{split}|{x['voice']}|{x['sentence']}|{emotion}|{first['seed']}|{second['seed']}"
            expected_fields=dict(slot_id=slot,pair_id=slot+'|'+role,kind='opposite',role=role,speaker=str(x['voice']),emotion=x['emotion'],ctrl='3,3,3',text=x['text'],split=split,winner='long_waves/'+win+'.wav',loser='long_waves/'+lose+'.wav',source=x['emotion_reference'],emo_vec='long_bundle/vectors/'+x['vector'],prompt_wav='esd/'+x['prompt'],prompt_text=x['prompt_text'],target_word=x['target_word'],target_position=str(x['word_index']),input_vector_sha256=x['input_vector_float32_sha256'],checkpoint_sha256=PARENT,prompt_preprocessing='trim_plus_50ms',winner_seed=str(x['seed']),loser_seed=str(y['seed']),winner_seed_offset=str(x['seed_offset']),loser_seed_offset=str(y['seed_offset']))
            expect(all(row[k]==v for k,v in expected_fields.items()) and emotion==x['emotion'] and json.loads(row['emphasis_span'])==x['emphasis_span'] and json.loads(row['pause_span']) is None and json.loads(row['second_emphasis_span']) is None,'Directed condition differs from sealed request')
            expect(all(float(row[k])==x[t] for k,t in [('seconds','target_seconds'),('prompt_seconds','prompt_seconds'),('total_seconds_budget','total_seconds_budget')]) and int(row['output_samples'])==(x['duration_frames']-x['prompt_cut_frames']-1)*256,'Wrong duration or condition')
            for k,ident in [('winner',win),('loser',lose)]:
                digest=row[k+'_sha256'];expect(bool(re.fullmatch('[a-f0-9]{64}',digest)) and waves.setdefault(ident,digest)==digest,'Foreign or conflicting WAV digest')
                if a['range_rule']=='registered_clip_verdicts':expect(expected_hash[ident]==digest,'Other waveform in range decision')
            seen.add((canonical,role));count[split]+=1;admitted.append(row)
        counts[emotion]={k:count[k]//2 for k in ('train','val')}
    expect(seen=={(q,r) for q in expected for r in ('usual','alternate')} and counts==d['counts'],'Incomplete approved table')
    expect(d['training_may_be_checked'] is True and sum(n['train'] for n in counts.values())>=20 and sum(n['val'] for n in counts.values())>0,'Training fixture too small')
    return dict(census=c,directed=d,decision=a,counts=counts,req=req,rows=admitted,waves=waves)
def issue(census,directed,decision,approved_sha,generator,out,technical=False):
    evidence=validate(census,directed,decision,approved_sha,generator)
    is_fixture=any(bool(evidence[k].get('technical_fixture')) for k in ('decision','directed','census'))
    expect(is_fixture==technical,'Fixture and real admission cannot be mixed')
    if not technical:
        c=evidence['census']
        expect(c.get('assigned_clips')==17280 and c.get('assigned_slots')==34560 and all(k in c['returned_evidence'] for k in ('detector','whisper','wavlm','audiojev','words','acoustics')),'Missing full production measurement chain')
    expect(not out.exists(),'Handoff exists')
    out.mkdir(parents=False,exist_ok=False)
    for name in sorted(NAMES|{'directed_table_receipt.json'}):copy_new(directed/name,out/name)
    for name in evidence['directed']['final_census_sha256']:copy_new(safe(directed/'final_census',name),safe(out,'final_census/'+name))
    copy_new(census/'receipt.json',out/'census_receipt.json');copy_new(decision,out/'decision.json')
    if evidence['decision']['range_rule']=='registered_clip_verdicts':copy_new(safe(decision.parent,evidence['decision']['range_table']),out/'range_verdicts.csv')
    stamp=dict(schema=1,technical_fixture=technical,author_decision_sha256=approved_sha,census_sha256=sha(census/'receipt.json'),request_sha256=REQUESTS,generation_release_sha256=GEN,generation_replay_sha256=evidence['directed']['generation_replay_sha256'],code_sha256=sha(Path(__file__)),files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()},counts=evidence['counts'])
    put(out/'handoff.json',stamp);print('handoff SHA-256:',sha(out/'handoff.json'));return stamp
def check_audio(p,samples):
    # Numeric float WAV generated by soundfile, without decoding samples. Hash checked separately.
    with p.open('rb') as f:
        f.seek(0,2);end=f.tell();f.seek(0)
        expect(f.read(4)==b'RIFF','WAV is not RIFF');raw_size=f.read(4)
        expect(len(raw_size)==4 and struct.unpack('<I',raw_size)[0]+8==end and f.read(4)==b'WAVE','Wrong RIFF container length or type')
        fmt=None;frames=None
        while raw:=f.read(8):
            expect(len(raw)==8,'Incomplete chunk');tag,length=struct.unpack('<4sI',raw)
            expect(f.tell()+length+(length%2)<=end,'Incomplete WAV chunk payload')
            if tag==b'fmt ':
                expect(fmt is None and length>=16,'Duplicate or short WAV format');data=f.read(length);fmt=struct.unpack_from('<HHIIHH',data)
            elif tag==b'data':
                expect(frames is None,'Duplicate WAV data chunk');frames=length;f.seek(length,1)
            else:f.seek(length,1)
            if length%2:f.seek(1,1)
        expect(fmt and fmt[0]==3 and fmt[1]==1 and fmt[2]==24000 and fmt[4]==4 and fmt[5]==32 and frames==samples*4,'Wrong float WAV format or samples')
def catalog(path):return {r['key']:(int(r['bytes']),r['sha256']) for r in rows(path)}
def new_catalog(path,entries):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('key','bytes','sha256'))
        for key,(n,h) in sorted(entries.items()):w.writerow([key,n,h])
def physical_probe(key,p,expected,samples):
    expect(p.is_file(),'Missing physical asset '+key)
    if samples is not None:check_audio(p,samples)
    return p.stat().st_size,sha(p)
def prepare_layout(shared,generator,code,pack,pack_hash,replay_path,journal_dir,target,esd,technical_probe=None):
    expect(not (target/'bundle').exists() and not (target/'bundle').is_symlink(),'Existing bundle is immutable')
    receipt=js(pack/'handoff.json');expect(sha(pack/'handoff.json')==pack_hash and receipt['generation_release_sha256']==GEN and receipt['code_sha256']==sha(Path(__file__)),'Wrong handoff or preparer')
    expect(receipt.get('technical_fixture') is (technical_probe is not None),'Technical fixture cannot serve as a real handoff')
    for name,digest in receipt['files'].items():expect(sha(safe(pack,name))==digest,'Changed handoff file '+name)
    expect(NAMES|{'directed_table_receipt.json','decision.json','census_receipt.json'}<=set(receipt['files']),'Missing handoff member')
    a=js(pack/'decision.json');d=js(pack/'directed_table_receipt.json');c=js(pack/'census_receipt.json')
    expect(a.get('author_confirms_pool') is True and bool(str(a.get('logbook_entry','')).strip()) and sha(pack/'decision.json')==receipt['author_decision_sha256']==d['decision_sha256'] and sha(pack/'census_receipt.json')==receipt['census_sha256']==a['census_sha256']==d['census_sha256'],'Missing genuine stop-2 chain')
    req=roster(generator);replay=js(replay_path)
    expect(sha(replay_path)==receipt['generation_replay_sha256']==c['returned_evidence']['generation_replay_sha256']==d['generation_replay_sha256'] and d['request_sha256']==REQUESTS and c['returned_evidence']['request_sha256']==REQUESTS,'Different replay')
    j={}
    for n in range(1,7):
        name=f'generated_{n}of6.jsonl';p=journal_dir/name
        expect(sha(p)==replay['new']['journal_sha256'][name],'Wrong cluster journal')
        for line in p.read_bytes().splitlines():
            r=json.loads(line);expect(r['id'] not in j,'Duplicate generated identifier');j[r['id']]=r
    expect(j.keys()==req.keys(),'Missing generated IDs')
    old=js(shared/'common_receipt.json');history=js(shared/'first/receipt.json')
    expect(sha(shared/'common_receipt.json')==COMMON and sha(shared/'first/receipt.json')==FIRST and sha(shared/'assets.csv')==old['assets_sha256'] and sha(shared/'first/assets.csv')==history['assets_sha256'],'Wrong installed historical sources')
    expect(sha(code/'train_dpo_markers_long.py')==TRAINER and sha(code/'portable_inputs_long.py')==INPUT_READER and sha(code/'preference_markers.py')=='9bdcd315b8abce9872737cb55b1f7f41d9157bbcd16577506d24d75169087f4b' and sha(code/'slot_training.py')=='6962cc44dc3c0576cf3dc5c3f6d8fc0a3c150e8e401a01844e3be997367a817b','Unreviewed trainer modules')
    common_assets=catalog(shared/'assets.csv');old_pairs=catalog(shared/'first/assets.csv')
    target.mkdir(parents=False,exist_ok=True)
    import tempfile
    bundle=Path(tempfile.mkdtemp(prefix='.input_build_',dir=target));pool=bundle/'long';pool.mkdir()
    # Copy only the nine locally required replay/label files. Large shared data stay in their installed locations.
    for key,(n,h) in common_assets.items():
        if key.startswith('bundle/'):
            fragment=key.split('/',1)[1];p=safe(shared,fragment);q=safe(bundle,fragment)
            expect(p.stat().st_size==n and sha(p)==h,'Changed shared file');copy_new(p,q)
    copy_new(shared/'assets.csv',bundle/'assets.csv')
    if technical_probe is not None:
        old['technical_fixture']='Synthetic verdicts and byte stubs; no real release'
        old['local_gate']['released']=False
    old['recipe'].update(VARIANT);put(bundle/'common_receipt.json',old)
    physical=safe(generator.parent,'generated'); assets={};origins=Counter();checked={}
    def add(key,p,expected=None,nsamples=None):
        if key not in checked:
            probe=technical_probe or physical_probe
            checked[key]=probe(key,p,expected,nsamples) if not key.startswith('bundle/') else physical_probe(key,p,expected,nsamples)
        n,h=checked[key]
        expect(expected is None or h==expected,'Unexpected file bytes '+key)
        if key in common_assets:expect(common_assets[key]==(n,h),'Conflict with common catalog')
        else:assets[key]=(n,h)
    for emo in EMOTIONS:
        name=emo+'.csv';q=pool/name;copy_new(pack/name,q);expect(sha(q)==d['files'][name],'Changed directed table');add('bundle/long/'+name,q,d['files'][name])
        for r in rows(q):
            for col in ('winner','loser'):
                key=r[col];ident=key.split('/',1)[1].removesuffix('.wav');request=req[ident];rec=j[ident]
                expect(key=='long_waves/'+ident+'.wav' and rec['sha256']==r[col+'_sha256'] and rec['samples']==int(r['output_samples']),'Mismatch between accepted pair and journal')
                add(key,safe(physical,ident+'.wav'),rec['sha256'],rec['samples'])
            win=req[r['winner'].split('/',1)[1][:-4]]
            expect(r['prompt_wav']=='esd/'+win['prompt'] and r['source']==win['emotion_reference'] and r['emo_vec']=='long_bundle/vectors/'+win['vector'],'Foreign paths')
            add(r['prompt_wav'],safe(esd,win['prompt']),win['prompt_sha256'])
            add(r['emo_vec'],safe(generator,'vectors/'+win['vector']),win['vector_sha256'])
            key='esd/'+win['emotion_reference'];key_known=common_assets.get(key) or old_pairs.get(key)
            if key not in checked:origins['historical_digest' if key_known else 'recorded_on_cluster']+=1
            add(key,safe(esd,win['emotion_reference']),key_known[1] if key_known else None)
    attachments=['handoff.json','decision.json','census_receipt.json','directed_table_receipt.json']+[n for n in receipt['files'] if n=='range_verdicts.csv' or n.startswith('final_census/')]
    for name in attachments:
        copy_new(pack/name,pool/name);add('bundle/long/'+name,pool/name,sha(pack/name))
    new_catalog(pool/'assets.csv',assets)
    h=dict(history['historical_provenance']);h.update(pair_tables_sha256=[d['files'][e+'.csv'] for e in EMOTIONS],registered_assignments_sha256=REQUESTS,pair_count_sha256=sha(pack/'directed_table_receipt.json'),trainer_sha256=TRAINER,marker_input_sha256=sha(code/'preference_markers.py'),slot_helper_sha256=sha(code/'slot_training.py'))
    document=dict(schema=1,pool='long',splits=d['splits'],counts=d['counts'],historical_provenance=h,supervised_and_replay_history=dict(original_common_sha256=COMMON,original_first_pool_receipt_sha256=FIRST),decision_sha256=sha(pack/'decision.json'),generation_replay_sha256=sha(replay_path),accepted_directed_table_receipt_sha256=sha(pack/'directed_table_receipt.json'),source_waveform_provenance=dict(origins),assets_sha256=sha(pool/'assets.csv'),common_sha256=sha(bundle/'common_receipt.json'))
    if technical_probe is not None:document['technical_fixture']='No production use; the common gate is closed.'
    put(pool/'receipt.json',document)
    if technical_probe is None:
        # Validate every shared and per-pool byte on the cluster before exposing the bundle.
        import importlib.util
        spec=importlib.util.spec_from_file_location('checked_long_reader',code/'portable_inputs_long.py')
        reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
        old_esd=os.environ.get('EMPHASIS_ESD');os.environ['EMPHASIS_ESD']=str(esd)
        try:
            checks=reader.PortableInputs(bundle,'long');checks.verify_files();checks.verify_recipe(old['recipe'])
        finally:
            if old_esd is None:os.environ.pop('EMPHASIS_ESD',None)
            else:os.environ['EMPHASIS_ESD']=old_esd
    # Copy to a new exclusively reserved directory only after complete validation.
    # No directory replacement, rename flags, symlinks, or hardlinks are needed on NFS.
    final=target/'bundle';final.mkdir(exist_ok=False)
    for p in sorted(bundle.rglob('*')):
        if p.is_file() and p!=pool/'receipt.json':copy_new(p,final/p.relative_to(bundle))
    # Receipt is last; the trainer fails closed on an incomplete or interrupted transfer.
    copy_new(pool/'receipt.json',final/'long/receipt.json')
    for p in bundle.rglob('*'):
        if p.is_file():expect(sha(p)==sha(final/p.relative_to(bundle)),'Failed copy verification')
    # The staging comparison remains as evidence; no original or temporary directory is deleted.
    return document
def main():
    p=argparse.ArgumentParser(description=__doc__);cmd=p.add_subparsers(dest='operation',required=True)
    a=cmd.add_parser('handoff')
    for k in ('census','tables','decision','generator','out'):a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--decision-sha256',required=True)
    a=cmd.add_parser('cluster')
    for k in ('handoff','replay'):a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--handoff-sha256',required=True)
    args=p.parse_args()
    if args.operation=='handoff':issue(args.census,args.tables,args.decision,args.decision_sha256,args.generator,args.out);return
    expect(sys.platform.startswith('linux'),'Actual waveform checks only on the cluster')
    nas=Path('/nas/student/DavidFrank/f5tts');gen=nas/'emphasis_pool_long_20261204'
    result=prepare_layout(nas/'emphasis_runs_20261203/bundle',gen/'bundle',Path('/data/chi-gpu1/ge96xah/f5tts/thesis/experiments/emphasis_dpo'),args.handoff,args.handoff_sha256,args.replay,gen/'generated',nas/'emphasis_runs_long_20261204',Path('/data/chi-gpu1/ge96xah/data/ESD'))
    print(json.dumps(result,indent=2));print('Bundle prepared. Run the separate CPU trainer --check before submission.')
if __name__=='__main__':main()
