import random 
import pandas as pd
from generate_nodes import format_inp_file
from job_status import check_job_status
random.seed(42)

MATERIALS = {
    "Al": (69e9, 0.33),
    "Steel": (200e9, 0.3),
    "Ti": (110e9, 0.34)
}

def sample_parameters():
    Lx = random.uniform(0.01, 0.1)  # length in x direction (m)
    Ly = random.uniform(0.01, 0.1)  # length in y direction (m)
    Lz = random.uniform(0.01, 0.1)  # length in z direction (m)
    material = random.choice(list(MATERIALS.keys()))
    E, nu = MATERIALS[material]
    load = -random.uniform(100, 10000)  # load in z direction (N)
    return Lx, Ly, Lz, E, nu, load, material

def job_name():
    job_list = []
    failures = 0
    for i in range(1,1501):
        name = f"sim_{i:04d}"
        path = f"training_data/{name}"
        parameters = sample_parameters()
        format_inp_file(8,8,8, *parameters, f"{path}.inp")
        status = check_job_status(path) 
        if status is None:
            failures += 1
            continue
        max_disp, max_vm = status 
        job_list.append((name, *parameters, max_disp, max_vm))

    return job_list, failures


def parquet_dataset ():
    job_list, failures = job_name()
    df = pd.DataFrame(job_list, columns=["job_id", "Lx", "Ly", "Lz", "E", "nu", "load", "material", "max_disp", "max_vm"])
    df.to_parquet("training_data/simulation_data.parquet")
    return df
        
if __name__ == "__main__":
    parquet_dataset()

