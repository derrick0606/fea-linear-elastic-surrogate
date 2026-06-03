import numpy as np 
def read_frd(path):
    disp = []
    stress = []
    in_disp = False
    in_stress = False
    with open(path) as f:
        for line in f:
            if "DISP" in line:
                in_disp = True
            elif "STRESS" in line:
                in_stress = True
            elif line.startswith(" -3"):
                in_disp = False
                in_stress = False
            elif in_disp and line.startswith(" -1"):
                ux = float(line[13:25])
                uy = float(line[25:37])
                uz = float(line[37:49])
                disp.append((ux, uy, uz))
            elif in_stress and line.startswith(" -1"):
                sxx = float(line[13:25])
                syy = float(line[25:37])
                szz = float(line[37:49])
                sxy = float(line[49:61])
                sxz = float(line[61:73])
                syz = float(line[73:85])
                stress.append((sxx, syy, szz, sxy, sxz, syz))
    return np.array(disp), np.array(stress)

def parse_out(path):
    disp, stress = read_frd(path)
    max_disp = np.linalg.norm(disp, axis=1).max()
    sxx = stress[:, 0]
    syy = stress[:, 1]
    szz = stress[:, 2]
    sxy = stress[:, 3]
    sxz = stress[:, 4]
    syz = stress[:, 5]
    max_vm = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * (sxy ** 2 + sxz ** 2 + syz ** 2)).max()
    
    return max_disp, max_vm

if __name__ == "__main__":
    print (parse_out("trial.frd"))