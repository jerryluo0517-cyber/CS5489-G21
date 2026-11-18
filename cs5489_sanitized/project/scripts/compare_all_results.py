"""Build a source-linked comparison of small-model experiments and official CLIPS+CLIC."""
import csv
import hashlib
import json
import runpy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
context = runpy.run_path(str(ROOT/'scripts/summarize_results.py'))
selected = context['selected']
records = context['records']

def latest_file(name):
    matching = [(p,d) for p,d in records if p.name==name]
    if not matching: raise RuntimeError(f'Missing completed result: {name}')
    return matching[-1]

fp, official_flickr = latest_file('flickr30k_official_clips_clic_redcaps.json')
wp, official_wino = latest_file('winoground_official_clips_clic_redcaps.json')
assert official_flickr['checkpoint']==official_wino['checkpoint']
assert official_flickr['model_revision']==official_wino['model_revision']
assert official_flickr['manifest_sha256']==hashlib.sha256((ROOT/'data/flickr30k/test.json').read_bytes()).hexdigest()
models=[]
for label in ['E0','E1','E2','E3','E3_2']:
    row=selected[label]
    assert row['flickr'] and row['wino'],f'{label}: test missing'
    models.append({'label':label,'architecture':'OpenAI CLIP ViT-B/32 QuickGELU',
                   'flickr':row['flickr'],'winoground':row['wino'],
                   'sources':{'train':str(row['train_path'].relative_to(ROOT)) if row['train_path'] else None,
                              'flickr':str(row['flickr_path'].relative_to(ROOT)),
                              'winoground':str(row['wino_path'].relative_to(ROOT))},
                   'training_config':row['train']['config'] if row['train'] else None})
models.append({'label':'官方 CLIPS+CLIC','architecture':'CLIPS ViT-L/14',
               'flickr':official_flickr,'winoground':official_wino,
               'sources':{'train':None,'flickr':str(fp.relative_to(ROOT)),'winoground':str(wp.relative_to(ROOT))},
               'training_config':None})
for m in models:
    f,w=m['flickr'],m['winoground']
    assert f['device']==w['device']=='cuda'
    assert f['images']==1000 and f['captions']==5000 and w['groups']==400
    assert f.get('checkpoint')==w.get('checkpoint'),m['label']
    for direction in ['text_to_image','image_to_text']:
        assert 0<=f[direction]['R@1']<=f[direction]['R@5']<=f[direction]['R@10']<=1
    assert 0<=w['group']<=min(w['text'],w['image'])<=1

report_dir=ROOT/'reports/full_comparison';report_dir.mkdir(exist_ok=True,parents=True)
record={'generated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'protocol':'Same saved Flickr30k test manifest: 1000 images/5000 captions; baseline.py Recall@1/5/10. Winoground strict inequalities on 400 groups. Model-specific preprocessing and tokenizer retained.',
        'models':models}
(report_dir/'results.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
fields=['model','architecture','t2i_R1_pct','t2i_R5_pct','t2i_R10_pct','i2t_R1_pct','i2t_R5_pct','i2t_R10_pct','wino_text_pct','wino_image_pct','wino_group_pct','wino_group_correct','flickr_source','winoground_source']
with (report_dir/'results.csv').open('w',newline='',encoding='utf-8-sig') as handle:
    writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
    for m in models:
        f,w=m['flickr'],m['winoground'];row={'model':m['label'],'architecture':m['architecture'],
                'wino_group_correct':round(w['group']*400),'flickr_source':m['sources']['flickr'],'winoground_source':m['sources']['winoground']}
        for direction,prefix in [('text_to_image','t2i'),('image_to_text','i2t')]:
            for k in [1,5,10]:row[f'{prefix}_R{k}_pct']=round(f[direction][f'R@{k}']*100,2)
        for key in ['text','image','group']:row[f'wino_{key}_pct']=round(w[key]*100,2)
        writer.writerow(row)

lines=['# Flickr30k 与 Winoground 全量结果对比','',f"生成时间：{record['generated_at']}。只使用本项目保存的 Linux/CUDA 测试记录，不包含旧 Mac 指标。",'',
       '## 对比范围与协议','',
       '- Flickr30k：同一份 `data/flickr30k/test.json`，1,000 张测试图片、5,000 条原始描述；每条文字从 1,000 图中检索，每张图从 5,000 描述中检索，同图任意正确描述命中即成功。',
       '- 官方模型直接复用项目 `baseline.py` 的 `encode_images`、`encode_texts`、`recall` 函数，batch size 16；余弦相似度、stable 排序、R@1/5/10 定义不变。保留各模型自己的正确预处理和 tokenizer，不强制用 ViT-B/32 的输入配置处理 CLIPS。',
       '- Winoground：全部 400 组，按相同四个严格不等式计算 Text、Image、Group。',
       '- 同一测试协议不等于同一模型条件。E0～E3_2 基于 OpenAI CLIP ViT-B/32；官方模型为更大的 CLIPS ViT-L/14，预训练体系和微调数据均不同。官方结果是模型能力参考，不能作为 CLIC 方法的同主干消融。','',
       '## 模型与训练条件','',
       '| 组别 | 主干 | 微调内容 |','| --- | --- | --- |',
       '| E0 | CLIP ViT-B/32 | 原始 OpenAI 权重，不微调 |',
       '| E1 | CLIP ViT-B/32 | Flickr30k 29,000 图，普通对比损失，3 轮，seed 5489 |',
       '| E2 | CLIP ViT-B/32 | 相同全量数据和主要配置，增加空间关系负例损失 |',
       '| E3 | CLIP ViT-B/32 | 29,000 张候选池，3,000 对拼图，2 轮，752 次更新 |',
       '| E3_2 | CLIP ViT-B/32 | 相同实现，1,000 对拼图，2 轮，252 次更新 |',
       '| 官方 CLIPS+CLIC | CLIPS ViT-L/14 | 作者 RedCaps/PixelProse 训练的公开权重，本项目未重训 |']
for direction,title in [('text_to_image','Flickr30k：文本→图片'),('image_to_text','Flickr30k：图片→文本')]:
    lines+=['',f'## {title}','','| 模型 | R@1 | R@5 | R@10 |','| --- | ---: | ---: | ---: |']
    for m in models:
        values=[f"{m['flickr'][direction][f'R@{k}']*100:.2f}%" for k in [1,5,10]]
        lines.append(f"| {m['label']} | {' | '.join(values)} |")
lines+=['','## Winoground','','| 模型 | Text | Image | Group | Group 通过组数 |','| --- | ---: | ---: | ---: | ---: |']
for m in models:
    values=[f"{m['winoground'][k]*100:.2f}%" for k in ['text','image','group']]
    lines.append(f"| {m['label']} | {' | '.join(values)} | {round(m['winoground']['group']*400)}/400 |")
lines+=['','## 结果解读','']
e1=models[1];e3=models[3];e32=models[4];off=models[5]
for base in [e1,e3,e32]:
    t=(off['flickr']['text_to_image']['R@1']-base['flickr']['text_to_image']['R@1'])*100
    i=(off['flickr']['image_to_text']['R@1']-base['flickr']['image_to_text']['R@1'])*100
    g=(off['winoground']['group']-base['winoground']['group'])*100
    lines.append(f"- 官方模型相对 {base['label']}：文本→图片 R@1 {t:+.2f}、图片→文本 R@1 {i:+.2f}、Group {g:+.2f} 个百分点。上述差距同时包含主干、预训练、数据和方法差异。")
lines+=['- 小模型对照中，E1 的检索 R@1 最好；E0 的 Winoground Group 最好。当前小模型微调均未超过原模型的 Group。',
        '- E3_2 的 Group 高于 E3，但只有一个种子，配对和更新次数也不同，不能仅据此认定 E3 过拟合。',
        '- 本项目微调使用 Flickr30k 训练划分；官方公开模型使用外部数据训练。测试清单一致，不代表训练条件一致。',
        '- 官方 CLIPS+CLIC 尚未与其相同 CLIPS 主干的未微调权重作本地对照，因此不能用这里相对 E0 的差值估算 CLIC 的纯方法收益。',
        '- 这里没有多种子误差条或显著性检验，不将少数组的差异解释为稳定收益。', '',
        '## 原始结果索引','','| 模型 | Flickr30k JSON | Winoground JSON |','| --- | --- | --- |']
for m in models:
    f,w=m['sources']['flickr'],m['sources']['winoground'];lines.append(f"| {m['label']} | [原始文件]({f}) | [原始文件]({w}) |")
lines+=['','## 可导出文件与复核','',
        '- [CSV：全部百分数与来源](reports/full_comparison/results.csv)',
        '- [JSON：全部原始指标及配置](reports/full_comparison/results.json)',
        '- [配对显著性与不确定性分析](reports/significance/显著性检验报告.md)',
        '- [小模型实验记录](开发机与集群结果记录.md)',
        '- [官方 Winoground 加载与评分协议](reports/official_clic_winoground/结果与协议.md)',
        '- 重新生成：`.venv/bin/python scripts/compare_all_results.py`。该命令只读指标并更新报告，不申请 GPU。',
        '- 本次官方 Flickr30k 原始 JSON 记录了测试 manifest 和评分源码 SHA256，缓存保留两侧归一化特征与图片 ID，供独立重算。']
(ROOT/'全量实验对比.md').write_text('\n'.join(lines)+'\n')
print('Comparison generated:',ROOT/'全量实验对比.md')
