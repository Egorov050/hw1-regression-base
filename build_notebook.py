from pathlib import Path
import json
import nbformat as nbf
base=Path(__file__).resolve().parent
source=json.loads((base/'notebook_source.json').read_text())
cells=[(nbf.v4.new_code_cell if c['type']=='code' else nbf.v4.new_markdown_cell)(c['source']) for c in source]
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
nbf.write(nb,base/'HW1_Regression_base_solution.ipynb')
