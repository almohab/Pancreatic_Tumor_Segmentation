sh('pip install -q nnunetv2==2.8.1 2>&1 | grep -v "requires\\|incompatible\\|resolver" | tail -2')   # before any training starts
sh('python -c "import numpy, torch, monai, importlib.metadata as m; print(numpy.__version__, torch.__version__, monai.__version__, m.version(\'nnunetv2\'))"')
