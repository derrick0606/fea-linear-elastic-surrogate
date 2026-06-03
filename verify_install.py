import numpy
import scipy 
import matplotlib
import meshio
import shutil
import subprocess
import torch
print(f"numpy version: {numpy.__version__}")
print(f"scipy version: {scipy.__version__}")
print(f"matplotlib version: {matplotlib.__version__}")
print(f"meshio version: {meshio.__version__}")
print(f"pytorch version: {torch.__version__}")


ccx_path = shutil.which("ccx")
print (f"ccx path: {ccx_path}")

if ccx_path is None:
    print("ccx is not found in PATH.")
else:
    result = subprocess.run([ccx_path, "--version"], capture_output=True, text=True)
    banner = result.stderr or result.stdout
    print(f"ccx banner: {banner}")