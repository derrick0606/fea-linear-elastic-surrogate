import subprocess
from parse_output import read_frd, parse_out

def check_job_status(job_id):
    result = subprocess.run(["ccx", job_id], capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR")
        return None
    elif result.returncode == 0:
        disp, stress = read_frd(job_id + ".frd")
        if disp.size == 0 or stress.size == 0:
            print("ERROR: No data found in FRD file.")
            return None
        max_disp, max_vm = parse_out(job_id + ".frd")
        if max_disp == 0 or max_vm == 0:
            print("ERROR: Max displacement or max von Mises stress is zero.")
            return None
        return max_disp, max_vm


if __name__ == "__main__":
    check_job_status("trial")
