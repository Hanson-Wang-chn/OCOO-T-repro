from pathlib import Path
import pandas as pd
import publish_results as report
from ocoot.data import BenchmarkData
from ocoot.state_compare.evaluation import paired_comparison

p=Path('archive/repro6/test_full_clamp0/metrics')
scores=paired_comparison(BenchmarkData('data/processed'),p,p)
state=pd.concat([scores.assign(comparison=mode) for mode in report.MODES])
contrast=state.rename(columns={'state':'esm2','ocoot_repro6':'onehot','n_state':'n_esm2','n_ocoot':'n_onehot','state_minus_ocoot_paired':'esm2_minus_onehot_paired'})
fit={'fit_seconds':5000,'trainable_parameters':34227816,'best':{'step':80000},'best_val_energy':{'step':100000}}
selection={'zero_floor':.05,'candidates':[{'zero_floor':.05,'shortfall':0.,'checks':{'PDCorr':True}}]}
test={'raw_stats':{'raw_max':7.5,'above_eval_max_count':0,'above_eval_max_fraction':0.}}
phases=[('2026-12-02T20:24:29+08:00','train','start','runs/train.log'),('2026-12-02T20:28:29+08:00','test','0','runs/test.log')]
result=report.render({g:(fit,selection,test,state) for g in report.GROUPS}, contrast, phases)
assert result.count('| 全局未见 |')==108 and result.count('| 其他细胞系已见 |')==108
assert result.count('<details>')==4
print('报告生成演练通过',len(result.splitlines()),'行')
