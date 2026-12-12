# nnU-Net v2 baseline, step 1 (CPU): convert MSD; hold out OUR test cases (and drop leakage duplicates)
# BEFORE fingerprinting so nnU-Net's planning/normalisation never sees them; plan + preprocess 3d_fullres.
sh('python scripts/00_download_msd.py --out /tmp/msd --stream > /tmp/download.log 2>&1; tail -2 /tmp/download.log; ls /tmp/msd/Task07_Pancreas/imagesTr | wc -l')
sh('nnUNetv2_convert_MSD_dataset -i /tmp/msd/Task07_Pancreas -overwrite_id 7')
raw = '/tmp/nnUNet_raw/Dataset007_Pancreas'
keep = set(sp['train']) | set(sp['val']) | set(sp['test']); os.makedirs(raw + '/excluded', exist_ok=True)
for f in sorted(os.listdir(raw + '/labelsTr')):
    cid = f[:-7]
    if cid not in keep:
        shutil.move(f'{raw}/labelsTr/{f}', f'{raw}/excluded/{f}'); shutil.move(f'{raw}/imagesTr/{cid}_0000.nii.gz', f'{raw}/excluded/{cid}_0000.nii.gz'); print('excluded', cid)
sh('python scripts/nnunet_baseline.py prepare > /tmp/nnunet_prepare.log 2>&1; tail -30 /tmp/nnunet_prepare.log')
assert os.path.exists('/kaggle/working/nnUNet_preprocessed/Dataset007_Pancreas/splits_final.json')
out = '/kaggle/working/nnUNet_raw/Dataset007_Pancreas'; os.makedirs(out, exist_ok=True)
for d in ('imagesTs_ourtest', 'labelsTs_ourtest'): shutil.copytree(f'{raw}/{d}', f'{out}/{d}', dirs_exist_ok=True)
shutil.copy(f'{raw}/dataset.json', out); shutil.copy('/tmp/nnunet_prepare.log', '/kaggle/working/')
sh(f'ls {raw}/imagesTr | wc -l; ls {out}/imagesTs_ourtest | wc -l; du -sh /kaggle/working/nnUNet_preprocessed/* /kaggle/working/nnUNet_raw')
pl = json.load(open('/kaggle/working/nnUNet_preprocessed/Dataset007_Pancreas/nnUNetPlans.json'))['configurations']['3d_fullres']
print({k: pl.get(k) for k in ('patch_size', 'batch_size', 'spacing', 'median_image_size_in_voxels')})
shutil.rmtree('/kaggle/working/pancseg_code')
