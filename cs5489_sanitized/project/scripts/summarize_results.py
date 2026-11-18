"""Summarize completed CUDA experiments, matching evaluation to training checkpoints."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    'E0': (None, 'baseline'),
    'E1': ('plain_train.json', 'plain_text_tower_best'),
    'E2': ('hard_train.json', 'hard_text_tower_best'),
    'E3': ('clic_local_train.json', 'clic_local_best'),
    'E3_2': ('clic_local_train.json', 'clic_local_best'),
}
records = []
for path in (ROOT / 'runs').glob('*/results/*.json'):
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError):
        continue
    if not isinstance(data, dict):
        continue  # Per-group predictions are a list, not an aggregate metric record.
    # CLIC training records do not carry a top-level device; config records it.
    if data.get('device', data.get('config', {}).get('device')) == 'cuda':
        records.append((path, data))
records.sort(key=lambda pair: pair[0].stat().st_mtime)

def latest(name, checkpoint=None, evaluation=False, group=None):
    matches = [(p, d) for p, d in records if p.name == name]
    if name == 'clic_local_train.json':
        matches = [(p, d) for p, d in matches
                   if p.parent.parent.name.startswith('e3_2_') == (group == 'E3_2')]
    if evaluation:
        matches = [(p, d) for p, d in matches if d.get('checkpoint') == checkpoint]
    return matches[-1] if matches else (None, None)

def percent(value):
    return '待完成' if value is None else f'{value * 100:.2f}%'

selected = {}
for label, (train_name, tag) in NAMES.items():
    train_path, train = latest(train_name, group=label) if train_name else (None, None)
    checkpoint = train.get('checkpoint') if train else None
    flickr_path, flickr = latest(f'flickr30k_{tag}.json', checkpoint, evaluation=True)
    wino_path, wino = latest(f'winoground_{tag}.json', checkpoint, evaluation=True)
    # A trained-model evaluation is valid only if its corresponding training record exists.
    if label != 'E0' and train is None:
        flickr_path, flickr, wino_path, wino = None, None, None, None
    selected[label] = {'train': train, 'train_path': train_path, 'flickr': flickr,
                       'flickr_path': flickr_path, 'wino': wino, 'wino_path': wino_path}

lines = ['# 开发机与计算集群实验结果记录', '',
         '由 `scripts/summarize_results.py` 从当前 `runs/` 原始 JSON 生成，仅收录 Linux/CUDA 记录。',
         '每组选择最新完成的训练，评测按完整 checkpoint 路径匹配；缺失结果标为待完成。', '',
         '## 训练配置与完成状态', '',
         '| 组别 | 训练数据/拼图对 | 验证图片 | 轮数 | Batch | 学习率 | 种子 | 最佳轮次 |',
         '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
         '| E0 | 原始 OpenAI CLIP，不微调 | — | — | — | — | — | — |']
for label in ['E1', 'E2', 'E3', 'E3_2']:
    data = selected[label]['train']
    if data is None:
        lines.append(f'| {label} | 待完成 | — | — | — | — | — | — |')
        continue
    c = data['config']
    dataset = f"{data['train_images']} 图" if 'train_images' in data else f"{data['pairs']} 对拼图（29,000 图候选池）"
    validation = data.get('validation_images', 1014 if c.get('val_limit') == 0 else c.get('val_limit'))
    lines.append(f"| {label} | {dataset} | {validation} | {c['epochs']} | {c['batch_size']} | {c['lr']} | {c['seed']} | {data['best_epoch']} |")
lines += ['', 'E1/E2 冻结图像编码器，更新文本编码器及 logit scale；E2 另加空间关系负例损失。',
          'E3 是 CLIC 思路改编，包含拼图多正例、词语交换负例和交替普通 CLIP 步骤，训练预算与 E1/E2 不同。', '',
          '## Flickr30k 测试（1,000 图、5,000 描述）', '',
          '| 指标 | ' + ' | '.join(NAMES) + ' |', '| --- | ' + ' | '.join(['---:'] * len(NAMES)) + ' |']
for direction, name in [('text_to_image', '文本→图片'), ('image_to_text', '图片→文本')]:
    for k in ['R@1', 'R@5', 'R@10']:
        values = [percent((selected[label]['flickr'] or {}).get(direction, {}).get(k)) for label in NAMES]
        lines.append(f"| {name} {k} | {' | '.join(values)} |")
lines += ['', '## Winoground 测试（400 组）', '', '| 指标 | ' + ' | '.join(NAMES) + ' |',
          '| --- | ' + ' | '.join(['---:'] * len(NAMES)) + ' |']
for key, name in [('text', 'Text'), ('image', 'Image'), ('group', 'Group')]:
    values = [percent((selected[label]['wino'] or {}).get(key)) for label in NAMES]
    lines.append(f"| {name} | {' | '.join(values)} |")
lines += ['', '## 原始记录索引', '', '| 组别 | 阶段 | 原始 JSON |', '| --- | --- | --- |']
for label, row in selected.items():
    for key, title in [('train_path', '训练'), ('flickr_path', 'Flickr30k'), ('wino_path', 'Winoground')]:
        path = row[key]
        if path:
            relative = path.relative_to(ROOT)
            lines.append(f'| {label} | {title} | [{relative}]({relative}) |')
lines += ['', '## 范围与解释', '',
          '- 所有分数为同一 Linux/CUDA 软件环境下的测试结果；旧 Mac 指标已删除。',
          '- E3_2 在同一实现下仅将拼图对数从 3,000 改为 1,000，保持 29,000 张候选池和 1,014 张验证图不变，结果独立于 E3。',
          '- 本表为单一种子结果，不用于宣称统计显著性。验证集选模，Winoground 仅作最终测试。',
          '- E3 的数据覆盖与 E2 规则负例覆盖见 [实验清单](reports/e2_e3_20261114/experiment_manifest.json)。规则改写不保证负描述一定与图片矛盾。',
          '- 旧根目录 `checkpoints/`、`cache/` 的 Mac 模型与特征不作为当前结果或初始权重；有效记录以表中链接为准。',
          '- E3_2 的 1,000 对控制实验见 [对照报告](reports/e3_2_1000pairs/结果与分析.md)。',
          '- E2/E3 的配置、核验和解读见 [详细实验报告](reports/e2_e3_20261114/结果与分析.md)。',
          '- 官方 CLIPS ViT-L/14 的 Winoground 测试单独见 [官方模型评测](reports/official_clic_winoground/结果与协议.md)，不与本表小模型混作方法消融。',
          '- 包含官方模型两项测试的全量总表见 [全量实验对比](全量实验对比.md)。',
          '- 提交和故障检查见 [集群实验提交与检查指南](集群实验提交与检查指南.md)。']
output = ROOT / '开发机与集群结果记录.md'
output.write_text('\n'.join(lines) + '\n')
print('Updated:', output)
