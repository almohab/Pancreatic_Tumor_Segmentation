# Setup: code + preprocessed data from the pancseg-01-data output (read-only input).
import glob, os, shutil, subprocess, sys, json, time
import pandas as pd
plan = glob.glob('/kaggle/input/**/prep/plan.json', recursive=True); assert len(plan) == 1, plan
IN = plan[0].rsplit('/prep/', 1)[0]; print('input:', IN)
shutil.copytree(IN + '/pancseg_code', '/kaggle/working/pancseg_code', dirs_exist_ok=True)
os.chdir('/kaggle/working/pancseg_code')
def sh(c): print('+', c, flush=True); subprocess.run(c, shell=True, check=True)
os.makedirs('/kaggle/working/results', exist_ok=True)
# Leakage guard: bit-identical CT volumes (same image SHA-1) found by the inspection.
# Training set is kept unchanged; a test case duplicating a train/val case, or a val case
# duplicating a train case, is dropped from its subset (same rule as scripts/02b_resolve_duplicates.py).
sp = json.load(open(IN + '/results/splits.json')); pc = pd.read_csv(IN + '/results/dataset/per_case.csv')
pc = pc[pc.split == 'official_train']; train0 = list(sp['train'])
where = {c: s for s in ('train', 'val', 'test') for c in sp[s]}; sp['duplicates'] = []
for _, g in pc.groupby('image_sha1'):
    ids = g.case_id.tolist()
    if len(ids) < 2: continue
    rem = []
    for c in ids:
        o = {where[x] for x in ids if x != c}
        if (where[c] == 'test' and o & {'train', 'val'}) or (where[c] == 'val' and 'train' in o): rem.append(c)
    for c in rem: sp[where[c]].remove(c)
    sp['duplicates'].append(dict(group=ids, subsets={c: where[c] for c in ids}, removed=rem)); print('duplicates:', sp['duplicates'][-1])
assert sp['train'] == train0
sp['counts'] = {k: len(sp[k]) for k in ('train', 'val', 'test')}; print(sp['counts'])
SPL = '/kaggle/working/results/splits.json'; json.dump(sp, open(SPL, 'w'), indent=1)
