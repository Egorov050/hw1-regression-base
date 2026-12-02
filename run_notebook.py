from pathlib import Path
import os
os.environ['JUPYTER_PATH']=str(Path('.venv/share/jupyter').resolve())
os.environ['MPLCONFIGDIR']=str(Path('.matplotlib').resolve())
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import nbformat
from nbclient import NotebookClient
p=Path('HW1_Regression_base_solution.ipynb')
nb=nbformat.read(p,as_version=4)
def progress(cell,cell_index,**kwargs):
    if cell.cell_type=='code':print(f'Running cell {cell_index+1}/{len(nb.cells)}',flush=True)
client=NotebookClient(nb,timeout=900,kernel_name='regression-base',resources={'metadata':{'path':str(Path.cwd())}},on_cell_start=progress)
try:client.execute()
finally:nbformat.write(nb,p)
print('NOTEBOOK COMPLETED',flush=True)
