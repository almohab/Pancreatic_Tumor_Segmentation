# Post-hoc PG-Seg refinement (pre-registered 11 Dec 2026 ~21:35 WIB; see EXPERIMENT_LOG): add the two declared
# variants. Exact-match edits (each anchor must occur once) + SHA-256 check of the resulting files.
import hashlib
EDITS = json.loads(r'''{"pancseg/losses.py": [["                 lambda_m=1.0, lambda_c=1.0, dilate=(7, 7, 3))\n        v.update(variant or {})\n        self.v = v\n", "                 lambda_m=1.0, lambda_c=1.0, dilate=(7, 7, 3), warmup_epochs=0)\n        v.update(variant or {})\n        self.v = v\n        self.epoch = 0\n\n    def set_epoch(self, epoch):\n        \"\"\"Curriculum for the conditional term (only used when warmup_epochs > 0).\"\"\"\n        self.epoch = epoch\n"], ["                loss = loss + v[\"lambda_c\"] * (masked_bce_logits(t, T, M) + cl)\n", "                lam_c = v[\"lambda_c\"] * (min(1.0, self.epoch / v[\"warmup_epochs\"]) if v[\"warmup_epochs\"] else 1.0)\n                loss = loss + lam_c * (masked_bce_logits(t, T, M) + cl)\n"], ["    \"A5_no_marginal\":    dict(model=\"resunet\", head=\"gated\", variant=dict(marginal_tumor=False)),\n", "    \"A5_no_marginal\":    dict(model=\"resunet\", head=\"gated\", variant=dict(marginal_tumor=False)),\n    # Post-hoc refinement (declared 11 Dec 2026 21:30 WIB, after the PGSeg test result was known; selected on\n    # the validation set only): rebalance the conditional tumor term against the pancreas term.\n    \"PGSeg_lc05\":        dict(model=\"resunet\", head=\"gated\", variant=dict(lambda_c=0.5)),\n    \"PGSeg_warmup\":      dict(model=\"resunet\", head=\"gated\", variant=dict(warmup_epochs=50)),\n"]], "scripts/train.py": [["    for ep in range(start_epoch, tc[\"epochs\"]):\n", "    for ep in range(start_epoch, tc[\"epochs\"]):\n        if hasattr(loss_fn, \"set_epoch\"):\n            loss_fn.set_epoch(ep)\n"]]}''')
for f, eds in EDITS.items():
    s = open(f).read()
    for a, b in eds:
        assert s.count(a) == 1, (f, a[:50]); s = s.replace(a, b)
    open(f, 'w').write(s)
SHA = {'pancseg/losses.py': '83dc63b7ba18245a2524da3f7b9a07a8e1560913438e9f8923565853474de88d',
       'scripts/train.py': 'bb502a7770a0e7ed12a4382247d0bf151de2deda62c2e1ad1fab66f72b2021cb'}
for f, h in SHA.items():
    got = hashlib.sha256(open(f, 'rb').read()).hexdigest(); print(f, got); assert got == h, f
