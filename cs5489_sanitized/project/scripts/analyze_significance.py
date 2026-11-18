"""Paired fixed-test-set inference; image-cluster Flickr30k and group-level Winoground."""
import argparse,csv,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/significance'
SEED=5489
BOOTSTRAPS=50000
METRICS=['t2i_R1','t2i_R5','t2i_R10','i2t_R1','i2t_R5','i2t_R10','wino_text','wino_image','wino_group']

def exact_mcnemar(d):
    plus=int(np.sum(d>0));minus=int(np.sum(d<0));n=plus+minus
    if not n:return 1.
    return min(1.,2*sum(math.comb(n,k) for k in range(min(plus,minus)+1))/(2**n))

def exact_signflip(d):
    d=np.asarray(d,dtype=int);observed=abs(int(d.sum()))
    if observed==0:return 1.
    pmf=np.array([1.]);offset=0
    for weight in sorted(set(abs(d))-{0}):
        n=int(np.sum(abs(d)==weight));component=np.zeros(2*weight*n+1)
        component[::2*weight]=np.array([math.comb(n,j)/(2**n) for j in range(n+1)])
        pmf=np.convolve(pmf,component);offset+=weight*n
    assert abs(float(pmf.sum())-1)<1e-10
    return min(1.,float(pmf[np.abs(np.arange(len(pmf))-offset)>=observed].sum()))

def holm(p):
    p=np.asarray(p);order=np.argsort(p);adjusted=np.empty(len(p));maximum=0.
    for rank,index in enumerate(order):
        maximum=max(maximum,(len(p)-rank)*p[index]);adjusted[index]=min(1.,maximum)
    return adjusted

def bootstrap_ci(values,scale,rng):
    values=np.asarray(values);unique,counts=np.unique(values,return_counts=True)
    if len(unique)==1:return [float(unique[0]/scale*100)]*2
    sampled=rng.multinomial(len(values),counts/len(values),size=BOOTSTRAPS)
    means=sampled@unique/len(values)/scale*100
    return np.quantile(means,[.025,.975]).tolist()

def wilson(values):
    n=len(values);p=float(np.mean(values));z=1.959963984540054
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,center-half)*100,min(1.,center+half)*100]

def self_check():
    assert abs(exact_mcnemar(np.ones(10,dtype=int))-.001953125)<1e-15
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])
    for d in [[1,2,-1],[1,-2],[2,3,-4,1],[1,1,1,-1]]:
        sums=[abs(sum(a*b for a,b in zip(signs,d))) for signs in itertools.product([-1,1],repeat=len(d))]
        brute=sum(v>=abs(sum(d)) for v in sums)/len(sums)
        assert abs(exact_signflip(d)-brute)<1e-12,(d,brute,exact_signflip(d))
    for d in [[1,1,-1],[1,-1],[1]*20+[-1]*4]:assert abs(exact_signflip(d)-exact_mcnemar(np.array(d)))<1e-12
    assert wilson(np.ones(1000))[0]<100 and wilson(np.zeros(400))[1]>0

p=argparse.ArgumentParser();p.add_argument('--predictions-dir',type=Path,required=True);a=p.parse_args()
self_check();OUT.mkdir(exist_ok=True,parents=True)
models=json.loads((ROOT/'reports/full_comparison/results.json').read_text())['models']
labels=[m['label'] for m in models]
manifest=json.loads((ROOT/'data/flickr30k/test.json').read_text())
assert len(manifest)==1000 and all(len(r['captions'])==5 for r in manifest)
image_ids=np.array([r['id'] for r in manifest]);caption_ids=np.repeat(image_ids,5)
fu=[];wu=[];fingerprints={};wino_ids=None
for model in models:
    name=model['label'];fpath=ROOT/model['sources']['flickr'];cache=list((fpath.parent.parent/'cache').glob('*.npz'));assert len(cache)==1
    saved=np.load(cache[0]);images,texts=saved['images'],saved['texts']
    assert images.shape[0]==1000 and texts.shape[0]==5000
    assert np.isfinite(images).all() and np.isfinite(texts).all()
    if 'image_ids' in saved:assert np.array_equal(saved['image_ids'],image_ids) and np.array_equal(saved['caption_ids'],caption_ids)
    units=[]
    for direction,q,g,qids,gids in [('text_to_image',texts,images,caption_ids,image_ids),('image_to_text',images,texts,image_ids,caption_ids)]:
        ranked=np.argsort(-(q@g.T),axis=1,kind='stable')[:,:10]
        hits=gids[ranked]==qids[:,None]
        for k in [1,5,10]:
            binary=hits[:,:k].any(axis=1)
            assert abs(float(binary.mean())-model['flickr'][direction][f'R@{k}'])<1e-12,(name,direction,k)
            units.append(binary.reshape(1000,5).sum(axis=1) if direction=='text_to_image' else binary.astype(int))
    fu.append(np.stack(units,axis=1))
    if name=='官方 CLIPS+CLIC':predpath=ROOT/model['sources']['winoground'];predpath=predpath.parent/'predictions.json'
    else:predpath=a.predictions_dir/f'{name}_predictions.json'
    pred=json.loads(predpath.read_text());mapping={r['id']:r for r in pred};assert len(mapping)==len(pred)==400
    if wino_ids is None:wino_ids=sorted(mapping)
    assert set(mapping)==set(wino_ids)
    arr=[]
    for id in wino_ids:
        r=mapping[id];s=np.array(r['scores_images_by_captions']);assert s.shape==(2,2) and np.isfinite(s).all()
        text=bool(s[0,0]>s[0,1] and s[1,1]>s[1,0]);image=bool(s[0,0]>s[1,0] and s[1,1]>s[0,1])
        assert [text,image,text and image]==[r['text_correct'],r['image_correct'],r['group_correct']]
        arr.append([text,image,text and image])
    arr=np.array(arr,dtype=np.int8)
    for j,key in enumerate(['text','image','group']):assert abs(arr[:,j].mean()-model['winoground'][key])<1e-12,(name,key)
    wu.append(arr)
    for path in [fpath,cache[0],predpath]:fingerprints[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    print('Recovered and matched all nine metrics:',name,flush=True)
fu=np.array(fu,dtype=np.int8);wu=np.array(wu,dtype=np.int8)
np.savez(OUT/'paired_outcomes.npz',flickr=fu,winoground=wu,labels=np.array(labels),image_ids=image_ids,winoground_ids=np.array(wino_ids))
rng=np.random.default_rng(SEED);results=[];score_cis=[]
for metric_index,metric in enumerate(METRICS):
    data=fu[:,:,metric_index] if metric_index<6 else wu[:,:,metric_index-6]
    scale=5 if metric_index<3 else 1
    for i,label in enumerate(labels):
        score_cis.append({'model':label,'metric':metric,'score_pct':float(data[i].mean()/scale*100),
                          'ci95_pct':bootstrap_ci(data[i],scale,rng) if metric_index<3 else wilson(data[i]),
                          'ci_method':'image-cluster percentile bootstrap' if metric_index<3 else 'Wilson score interval'})
    for i,j in itertools.combinations(range(len(labels)),2):
        d=data[j].astype(int)-data[i].astype(int)
        exact=exact_signflip(d) if metric_index<3 else exact_mcnemar(d)
        results.append({'model_a':labels[i],'model_b':labels[j],'metric':metric,'units':len(d),
                        'unit_type':'image (5 captions clustered)' if metric_index<3 else ('image' if metric_index<6 else 'Winoground group'),
                        'score_a_pct':float(data[i].mean()/scale*100),'score_b_pct':float(data[j].mean()/scale*100),
                        'difference_b_minus_a_pp':float(d.mean()/scale*100),'ci95_difference_pp':bootstrap_ci(d,scale,rng),
                        'p_raw':exact,'test':'exact image-cluster paired sign-flip' if metric_index<3 else 'exact McNemar',
                        'b_better_units':int(np.sum(d>0)),'a_better_units':int(np.sum(d<0))})
    print('Analyzed',metric,flush=True)
assert len(results)==135
adjusted=holm([r['p_raw'] for r in results])
for r,pvalue in zip(results,adjusted):r.update({'p_holm_global135':float(pvalue),'significant_global_05':bool(pvalue<.05)})
record={'scope':'Exploratory conditional fixed-checkpoint, fixed-gallery test-set inference; does not include training-seed variability or adaptive benchmark selection.',
        'seed':SEED,'bootstrap_resamples':BOOTSTRAPS,'confidence_level':.95,'multiple_comparison_family':'all 15 model pairs x 9 metrics = 135 tests; Holm global FWER .05',
        'score_intervals':score_cis,'paired_comparisons':results,'source_sha256':fingerprints}
(OUT/'analysis.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
fields=['model_a','model_b','metric','units','unit_type','score_a_pct','score_b_pct','difference_b_minus_a_pp','ci95_low_pp','ci95_high_pp','p_raw','p_holm_global135','significant_global_05','test','b_better_units','a_better_units']
with (OUT/'paired_comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for r in results:
        row={k:r[k] for k in fields if k in r};row['ci95_low_pp'],row['ci95_high_pp']=r['ci95_difference_pp'];w.writerow(row)
with (OUT/'score_intervals.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['model','metric','score_pct','ci95_low_pct','ci95_high_pct','ci_method']);w.writeheader()
    for r in score_cis:w.writerow({k:v for k,v in r.items() if k!='ci95_pct'}|{'ci95_low_pct':r['ci95_pct'][0],'ci95_high_pct':r['ci95_pct'][1]})
print('ALL STATISTICAL OUTPUTS COMPLETE',flush=True)
for r in results:
    if r['metric'] in ['t2i_R1','i2t_R1','wino_group'] and (r['model_a'],r['model_b']) in [('E0','E1'),('E1','E2'),('E3','E3_2'),('E0','官方 CLIPS+CLIC'),('E1','官方 CLIPS+CLIC')]:
        print(json.dumps(r,ensure_ascii=False),flush=True)
