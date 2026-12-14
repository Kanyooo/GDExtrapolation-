"""Run in VS Code with Python 3.12. Set MODE below or pass a command-line argument."""
import sys, subprocess, os
from pathlib import Path
MODE = 'verify'
root=Path(__file__).resolve().parent
os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'.mpl'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def run(path,*args):
    print(path,*args,flush=True)
    subprocess.run([sys.executable,str(root/path),*args],cwd=root,check=True)
mode=sys.argv[1] if len(sys.argv)>1 else MODE
if mode not in ['verify','plots','cpu','pep','all']: raise SystemExit('Choose verify, plots, cpu, pep or all')
if mode in ('verify','all'):
    run('pep/verify.py')
    run('pep/finite_gain_certificate.py')
    run("certificates/gh-finite-exact.py")
    run("certificates/gh-plane-verify.py")
if mode in ('cpu','all'):
    for name in ['period_experiment','verify_windows','verify_long']:
        run('src/'+name+'.py')
    run('noise/noise_control.py')
if mode in ('verify','cpu','all'):
    run('src/summarize.py')
    run('src/spectral_check.py')
if mode in ('pep','all'):
    run('pep/code/explore_factor.py','2','5','10','20','40')
    run('pep/code/mechanism_pairs.py')
    run('pep/code/launch_ablation.py','pep')
    run('pep/code/launch_ablation.py','tasks')
if mode in ('plots','cpu','all'):
    for name in ['draw','draw_appendix','draw_intro_spaced']:
        run('src/'+name+'.py')
print('Completed:',mode)
