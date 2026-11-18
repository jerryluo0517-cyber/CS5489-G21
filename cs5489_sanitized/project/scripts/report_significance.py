"""Render a transparent report from saved paired significance results."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/significance'
r=json.loads((OUT/'analysis.json').read_text())

def pv(x):return f'{x:.3g}'
def comparison(a,b,metric):
    return next(x for x in r['paired_comparisons'] if x['model_a']==a and x['model_b']==b and x['metric']==metric)

lines=['# 测试结果复核与配对显著性分析','','日期：2026-11-16。结论基于同一批测试样本上的配对比较，只针对当前保存的 checkpoint。','','## 结论','','1. **原分数可复核。** 六个模型的 Flickr30k 特征均恢复了相同 R@1/5/10；恢复原默认数值设置后，五个小模型的 Winoground 三项分数全部复现，官方模型逐组记录也与其原分数一致。未发现评分或样本数量不一致。','2. **E1 的检索提升有统计支持。** 相对 E0，两个方向 R@1 在全局多重校正后仍显著。','3. **E2 相比 E1 的两个 R@1 和 Group 差异不显著。** 现有结果不能证明空间规则负例带来稳定收益，也不能据一组差异认定其有害。','4. **没有统计证据支持“1,000 对的 Group 优于 3,000 对”，不能据此认定 3,000 对过拟合。** E3_2 Group 比 E3 多通过 3 组，但配对检验原始 p≈0.607，Holm 后为 1。另一方面，3,000 对的文本→图片 R@1 显著高于 1,000 对。','5. **小模型之间的 Group 差异全部未达显著。** E1 比 E0 低 2 个百分点同样不足以认定稳定下降。','6. **官方模型 Group 高于各个小模型的差异，在本次全局校正后达到阈值。** 相对 E0 的校正 p≈0.0452，接近 0.05；该模型主干和预训练均不同，不能归因于 CLIC 方法本身。','','以上“不显著”表示证据不足，不表示等效或不存在差异。统计显著性本身不证明实现正确，第一条来自单独的分数与数据一致性检查。','','## 关键配对比较','','差值方向为“后者 − 前者”，单位为百分点。区间是单项 95% 配对 bootstrap 区间；p 值为全部 135 项比较一起 Holm 校正后的值。区间没有多重校正，因此可能出现区间不含零而校正后不显著。','','| 比较 | 指标 | 差值 | 95% 差值区间 | 原始 p | 全局 Holm p | 校正后显著 |','| --- | --- | ---: | --- | ---: | ---: | --- |']
choices=[('E0','E1','t2i_R1'),('E0','E1','i2t_R1'),('E0','E1','wino_group'),('E1','E2','t2i_R1'),('E1','E2','i2t_R1'),('E1','E2','wino_group'),('E3','E3_2','t2i_R1'),('E3','E3_2','i2t_R1'),('E3','E3_2','wino_group'),('E0','官方 CLIPS+CLIC','wino_group'),('E1','官方 CLIPS+CLIC','t2i_R1'),('E1','官方 CLIPS+CLIC','i2t_R1'),('E1','官方 CLIPS+CLIC','wino_group')]
names={'t2i_R1':'文本→图片 R@1','i2t_R1':'图片→文本 R@1','wino_group':'Winoground Group'}
for a,b,m in choices:
 x=comparison(a,b,m);lo,hi=x['ci95_difference_pp'];lines.append(f"| {b} − {a} | {names[m]} | {x['difference_b_minus_a_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {pv(x['p_raw'])} | {pv(x['p_holm_global135'])} | {'是' if x['significant_global_05'] else '否'} |")
lines+=['','## Group 分数的不确定性','','下表使用单模型 Wilson 95% 区间，不能单凭两个区间是否重叠来代替配对检验。','','| 模型 | Group | 通过组数 | 单模型 95% 区间 |','| --- | ---: | ---: | --- |']
for v in r['score_intervals']:
 if v['metric']=='wino_group':
  lo,hi=v['ci95_pct'];lines.append(f"| {v['model']} | {v['score_pct']:.2f}% | {round(v['score_pct']*4)}/400 | [{lo:.2f}%, {hi:.2f}%] |")
x=comparison('E3','E3_2','wino_group')
lines+=['','## 为什么 1,000 对与 3,000 对的 Group 不足以判定过拟合','','E3 为 29/400，E3_2 为 32/400。逐组比较后，E3_2 单独答对 9 组，E3 单独答对 6 组，共 15 个不一致样本；净多对 3 组并不大于当前配对波动可解释的范围。差值 95% 区间为 [-1.00, +2.75] 个百分点，包含 0。','','此外两组更新次数分别为 752 和 252，随机配对不是嵌套子集，当前没有多种子结果。已有验证集检索也没有显示 3,000 对更差。因此不能把这个观测直接当作过拟合证据。','','## 评分复核及数值敏感性','','首次补采时显式关闭 cuDNN TF32，E3 Text 重算为 30.75%（123/400），与旧记录 31.00%（124/400）差 1 组。脚本检测到差异后停止；旧记录未覆盖。恢复原评测默认的 cuDNN TF32=True、matmul TF32=False 后，全部五个小模型的三项分数均与原记录一致。至少一组 Text 判断对数值设置敏感，支持谨慎解释一两组的变化。','','- 首次复核日志：[失败并保留的日志](../../runs/significance_predictions_20261116_094333_431359/job.log)。','- 正式配对输入：[原分数复现日志](../../runs/significance_predictions_20261116_095035_432153/job.log)。','- 正式补采作业：`pt-w0xdqff3`；只做推理，没有重新训练模型。','- 官方模型使用已有、关闭 TF32 的官方评测预测；这是对各模型已报告评测结果的比较，非统一主干／统一数值实现的纯方法消融。','','## 方法和范围','','- 六个模型，九项指标，全部 15 对比较：135 个检验统一 Holm FWER 0.05 校正。未根据结果改变比较族。','- 文本→图片按图片聚类五条描述，进行精确配对 sign-flip 检验；图片→文本与 Winoground 用精确双侧 McNemar。','- 差值区间为配对 percentile bootstrap，50,000 次，seed=5489；单模型二元得分用 Wilson 区间。','- 固定候选图库，区间只反映查询／Winoground 组采样的不确定性，不包含训练种子、训练数据变化或候选图库变化。','- 本次是探索性分析。此前已反复查看 Winoground 并提出规模实验；Holm 校正不能消除这种自适应测试集使用造成的选择偏差。不能将本次 p 值视为预注册的确认性结论。','- 旧小模型实验只保存了总分；补采总分全部一致，但无法与未保存的旧逐组判断作逐位对比。本报告检验的是补采得到的配对预测。',
        '- 测试样本间除同图五描述外的潜在关联未单独建模；结论只在所述采样假设下成立。','','实现的精确检验通过了小样本全枚举和已知 McNemar／Holm 例子的检查。没有引入 SciPy/statsmodels 运行依赖或修改模型环境。方法依据见 [方法与范围](方法与范围.md)。','','## 全量导出与复算','','- [全部 135 对比较 CSV](paired_comparisons.csv)：原始 p、全局校正 p、效应量和差值区间。','- [全部 54 项单模型分数及区间](score_intervals.csv)。','- [完整分析 JSON](analysis.json)：含方法设置、文件 SHA256、全部结果。','- [对齐后的逐样本命中数组](paired_outcomes.npz)。','- [原始六模型指标总表](../../全量实验对比.md)。','','```bash','cd .','PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python scripts/analyze_significance.py --predictions-dir "$PWD/runs/significance_predictions_20261116_095035_432153/predictions"','.venv/bin/python scripts/report_significance.py','```']
(OUT/'显著性检验报告.md').write_text('\n'.join(lines)+'\n')
print('Report written:',OUT/'显著性检验报告.md')
