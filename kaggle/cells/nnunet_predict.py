# Predict our 56 held-out test cases; primary = no test-time augmentation (same protocol as our models),
# supplementary = nnU-Net default mirroring TTA. Evaluate with the shared evaluator on the original grid.
fin = glob.glob('/kaggle/working/nnUNet_results/**/checkpoint_final.pth', recursive=True); print('finished:', bool(fin))
sh('find /kaggle/working/nnUNet_results -name "training_log*" -o -name "progress.png" | head')
if fin:
    raw = NN + '/nnUNet_raw/Dataset007_Pancreas/imagesTs_ourtest'
    for name, extra in (('nnUNet', '--disable_tta'), ('nnUNet_tta', '')):
        out = f'/kaggle/working/runs/{name}/pred_test'; os.makedirs(out, exist_ok=True)
        t0 = time.time()
        sh(f'nnUNetv2_predict -i {raw} -o {out} -d 7 -c 3d_fullres -f 0 -tr nnUNetTrainer_150ep -chk checkpoint_best.pth {extra} 2>&1 | tail -2')
        print(name, 'seconds per case', (time.time() - t0) / 56)
        sh(f'python scripts/evaluate.py --pred {out} --name {name} --msd {MSD} --splits {SPL} --out /kaggle/working/results/metrics 2>&1 | tail -3')
