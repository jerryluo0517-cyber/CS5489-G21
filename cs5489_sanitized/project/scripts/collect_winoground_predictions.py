"""Recover paired Winoground outcomes for already trained small models; never train."""
import argparse,gc,json,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from baseline import model_bundle,winoground_scores
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(exist_ok=True,parents=True)
assert torch.cuda.is_available()
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=True  # Match the original project evaluator default.
rows=load_from_disk(str(ROOT/'data/winoground'));assert len(rows)==400
models=json.loads((ROOT/'reports/full_comparison/results.json').read_text())['models']
mismatches=[]
print('Precision: fp32; matmul TF32:',torch.backends.cuda.matmul.allow_tf32,'cuDNN TF32:',torch.backends.cudnn.allow_tf32,flush=True)
for entry in models:
 if entry['label'] not in ['E0','E1','E2','E3','E3_2']:continue
 label=entry['label'];checkpoint=entry['winoground'].get('checkpoint')
 print('Loading',label,checkpoint,flush=True)
 model,preprocess,tokenizer,dev=model_bundle(checkpoint,requested_device='cuda')
 predictions=[];scores=[]
 with torch.inference_mode():
  for row in rows:
   images=torch.stack([preprocess(row[f'image_{i}'].convert('RGB')) for i in range(2)]).to(dev)
   texts=tokenizer([row['caption_0'],row['caption_1']]).to(dev)
   vi=F.normalize(model.encode_image(images).float(),dim=-1);vt=F.normalize(model.encode_text(texts).float(),dim=-1)
   s=(vi@vt.T).cpu().numpy();scores.append(s)
   text=bool(s[0,0]>s[0,1] and s[1,1]>s[1,0]);image=bool(s[0,0]>s[1,0] and s[1,1]>s[0,1])
   predictions.append({'id':row['id'],'scores_images_by_captions':s.tolist(),'text_correct':text,'image_correct':image,'group_correct':text and image})
 metrics=winoground_scores(np.array(scores))
 matches=all(value==entry['winoground'][key] for key,value in metrics.items())
 if not matches:mismatches.append({'model':label,'actual':metrics,'reference':{k:entry['winoground'][k] for k in metrics}})
 (a.output/f'{label}_predictions.json').write_text(json.dumps(predictions,indent=2))
 (a.output/f'{label}_verification.json').write_text(json.dumps({'checkpoint':checkpoint,'metrics':metrics,'matches_original_metrics':matches,'reference_metrics':{k:entry['winoground'][k] for k in metrics},'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32},indent=2))
 print(label,'400 groups verified:',metrics,flush=True)
 del model,preprocess,tokenizer,vi,vt,images,texts
 gc.collect();torch.cuda.empty_cache()
(a.output/'aggregate_verification.json').write_text(json.dumps({'mismatches':mismatches},indent=2))
assert not mismatches,mismatches
print('All five model prediction sets recovered and original metrics reproduced.',flush=True)
