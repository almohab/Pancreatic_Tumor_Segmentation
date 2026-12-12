# Print every text result into the log (for the manuscript) and zip results/ for download.
import zipfile
for f in sorted(glob.glob(R + '/**/*', recursive=True)):
    if f.endswith(('.md', '.json')) and '/metrics/' not in f or f.endswith('summary_means.csv') or f.endswith('_summary.json'):
        print('=====FILE', os.path.relpath(f, R)); print(open(f).read())
with zipfile.ZipFile('/kaggle/working/pancseg_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(R + '/**/*', recursive=True):
        if os.path.isfile(f): z.write(f, os.path.relpath(f, '/kaggle/working'))
sh('ls -la /kaggle/working/pancseg_results.zip')
