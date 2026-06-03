import numpy as np
def node_id(i,j,k,nx,ny): #node number for grid position i,j,k. 
    return 1 + i + j*(nx+1)+k*(nx+1)*(ny+1)

def generate_nodes(nx, ny, nz, Lx, Ly, Lz):
    dx = Lx/nx
    dy = Ly/ny
    dz = Lz/nz
    nodes = []
    for k in range(nz+1):
        for j in range(ny+1):
            for i in range(nx+1):
                nid = node_id(i,j,k,nx,ny)
                x = i*dx
                y = j*dy
                z = k*dz
                nodes.append((nid, x, y, z))
    return nodes

def generate_elements(nx,ny,nz):
    elements = []
    eid = 1 
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n1 = node_id(i,j,k,nx,ny)
                n2 = node_id(i+1,j,k,nx,ny)
                n3 = node_id(i+1,j+1,k,nx,ny)
                n4 = node_id(i,j+1,k,nx,ny)
                n5 = node_id(i,j,k+1,nx,ny)
                n6 = node_id(i+1,j,k+1,nx,ny)
                n7 = node_id(i+1,j+1,k+1,nx,ny)
                n8 = node_id(i,j+1,k+1,nx,ny)
                elements.append((eid, n1, n2, n3, n4, n5, n6, n7, n8))
                eid += 1
    return elements

def get_face_nodes(nx, ny, k_level):
    face_nodes = []
    for j in range (ny+1):
        for i in range(nx+1):
            nid = node_id(i,j,k_level,nx,ny)
            face_nodes.append(nid)
    return face_nodes
def apply_bc(nx,ny,nz,load):
    fixed_nodes = get_face_nodes(nx, ny, 0) #fix bottom face
    loaded_nodes = get_face_nodes(nx, ny, nz) #load top face
    load_per_node = load / len(loaded_nodes)
    return fixed_nodes, loaded_nodes, load_per_node
    
def format_inp_file(nx,ny,nz,Lx,Ly,Lz,E,nu,load,material,path):
    nodes = generate_nodes(nx, ny, nz, Lx, Ly, Lz)
    elements = generate_elements(nx, ny, nz)
    fixed_nodes, loaded_nodes, load_per_node = apply_bc(nx,ny,nz,load)
    lines = []
    # ------- Heading -------
    lines.append("*Heading")
    lines.append("Auto_generated Hex Mesh")
    # ------- Nodes -------
    lines.append("*Node")
    for nid, x, y, z in nodes: 
        lines.append(f"{nid},{x},{y},{z}")
    # ------- Elements -------
    lines.append("*Element, type=C3D8, ELSET =Eall")
    for e in elements:
        lines.append(",".join(str(n) for n in e))
    # ------- node sets -------
    lines.append("*NSET, NSET=Nfix")
    for start in range(0, len(fixed_nodes), 16):
        chunk = fixed_nodes[start:start+16]
        lines.append(",".join(str(n) for n in chunk))
    lines.append("*NSET, NSET=Nload")
    for start in range(0, len(loaded_nodes), 16):
        chunk = loaded_nodes[start:start+16]
        lines.append(",".join(str(n) for n in chunk))
    # ------- material -------
    lines.append(f"*Material, name={material}")
    lines.append("*Elastic")
    lines.append(f"{E}, {nu}")
    lines.append(f"*Solid Section, ELSET=Eall, MATERIAL={material}")
    # ------- step -------
    lines.append("*STEP")
    lines.append("*STATIC")
    lines.append("*BOUNDARY")
    lines.append("Nfix, 1, 3")
    lines.append("*CLOAD")
    lines.append(f"Nload, 3, {load_per_node}")
    lines.append("*NODE PRINT, NSET=Nload")
    lines.append("U")
    lines.append("*EL PRINT, ELSET=Eall")
    lines.append("S")
    lines.append("*NODE FILE")
    lines.append("U")
    lines.append("*EL FILE")
    lines.append("S")
    lines.append("*END STEP")
    # ------- write to file -------
    with open(path, "w") as f:
        f.write("\n".join(lines))

if __name__ == "__main__":
    format_inp_file(2, 2, 2, 1.0, 1.0, 1.0, 200e9, 0.0, -1e6, "Steel","trial")