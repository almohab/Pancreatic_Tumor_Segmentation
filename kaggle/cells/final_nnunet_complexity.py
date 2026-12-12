# nnU-Net complexity (its own plan: patch 40x224x224) and training time from its log.
try:
    sh('pip install -q nnunetv2==2.8.1 2>&1 | tail -1')
    import torch, re
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from fvcore.nn import FlopCountAnalysis
    pf = glob.glob('/kaggle/input/**/nnUNet_results/**/plans.json', recursive=True)[0]
    pl = json.load(open(pf)); cf = pl['configurations']['3d_fullres']; ar = cf['architecture']
    net = get_network_from_plans(ar['network_class_name'], ar['arch_kwargs'], ar['_kw_requires_import'], 1, 3,
                                 allow_init=True, deep_supervision=False).eval()
    params = sum(p.numel() for p in net.parameters())
    gfl = FlopCountAnalysis(net, torch.zeros(1, 1, *cf['patch_size'])).unsupported_ops_warnings(False).total() / 1e9
    lg = open(glob.glob('/kaggle/input/**/nnUNet_results/**/training_log_*.txt', recursive=True)[0]).read()
    et = [float(x) for x in re.findall(r'Epoch time: ([0-9.]+) s', lg)]
    res = dict(method='nnUNet', params_M=params / 1e6, GFLOPs_per_patch=gfl, patch=cf['patch_size'],
               batch=cf['batch_size'], epochs_logged=len(et), train_h=sum(et) / 3600)
    print(res); json.dump(res, open(R + '/tables/complexity_nnUNet.json', 'w'), indent=1)
except Exception as ex:
    print('nnU-Net complexity failed:', repr(ex))
