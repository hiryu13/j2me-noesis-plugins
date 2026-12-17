from inc_noesis import *
import math
import os

def registerNoesisTypes():
    handle = noesis.register("MascotCapsule model", ".mbac")
    noesis.setHandlerTypeCheck(handle, mbacCheckType)
    noesis.setHandlerLoadModel(handle, mbacLoadModel)
    return 1

MBAC_HEADER = 0x424D
MTRA_HEADER = 0x544D
MAGNITUDE = [8, 10, 13, 16]
DIRECTION = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0]
]
TO_RADIANS = math.pi / 2048.0
UV_SCALE = 256.0
ANIM_FPS = 15.0

def mbacCheckType(data):
    if len(data) < 12:
        return 0
    bs = NoeBitStream(data)
    if bs.readUShort() != MBAC_HEADER:
        return 0
    ver = bs.readUShort()
    if ver < 2 or ver > 5:
        return 0
    return 1

def findTexturePath(src_path):
    if not src_path:
        return ""
    base_dir = os.path.dirname(src_path)
    stem = os.path.splitext(os.path.basename(src_path))[0]
    for candidate in (stem + ".bmp", stem + ".png", "obj_tex.bmp"):
        p = os.path.join(base_dir, candidate)
        if os.path.exists(p):
            return p
    return ""

def findMtraPath(src_path):
    if not src_path:
        return ""
    base_dir = os.path.dirname(src_path)
    stem = os.path.splitext(os.path.basename(src_path))[0]
    candidates = [stem + ".mtra", stem + "_motion.mtra"]
    if stem.lower() == "ayame":
        candidates.append("a_motion.mtra")
    for candidate in candidates:
        p = os.path.join(base_dir, candidate)
        if os.path.exists(p):
            return p
    return ""

def evalVec3(track, kgf, default=(0.0, 0.0, 0.0)):
    if not track:
        return default
    if kgf <= track[0][0]:
        return (track[0][1], track[0][2], track[0][3])
    if kgf >= track[-1][0]:
        return (track[-1][1], track[-1][2], track[-1][3])
    for i in range(len(track) - 2, -1, -1):
        pk = track[i][0]
        if pk > kgf:
            continue
        x, y, z = track[i][1], track[i][2], track[i][3]
        if pk == kgf:
            return (x, y, z)
        nk, nx, ny, nz = track[i + 1]
        delta = (kgf - pk) / float(nk - pk)
        return (x + (nx - x) * delta, y + (ny - y) * delta, z + (nz - z) * delta)
    return default

def evalFloat(track, kgf, default=0.0):
    if not track:
        return default
    if kgf <= track[0][0]:
        return track[0][1]
    if kgf >= track[-1][0]:
        return track[-1][1]
    for i in range(len(track) - 2, -1, -1):
        pk = track[i][0]
        if pk > kgf:
            continue
        val = track[i][1]
        if pk == kgf:
            return val
        nk, nval = track[i + 1]
        return val + (nval - val) / float(nk - pk) * (kgf - pk)
    return default

def buildActionBoneMatrix(b_act, kgf):
    atype = b_act["type"]
    if atype == 0:
        return b_act["matrix"]
    if atype == 1:
        return NoeMat43()

    m = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0
    ]

    if "translate" in b_act:
        tx, ty, tz = evalVec3(b_act["translate"], kgf)
        m[3], m[7], m[11] = tx, ty, tz

    if "rotate" in b_act:
        x, y, z = evalVec3(b_act["rotate"], kgf, (0.0, 0.0, 1.0))
        length = math.sqrt(x * x + y * y + z * z)
        if length > 0.0:
            rld = 1.0 / length
            x *= rld
            y *= rld
            z *= rld
        else:
            x, y, z = 0.0, 0.0, 1.0

        xx = x * x
        yy = y * y
        if xx > 0.0 or yy > 0.0:
            a = (1.0 - z) / (yy + xx)
            b = a * -(x * y)
            m[0], m[1], m[2] = z + yy * a, b, x
            m[4], m[5], m[6] = b, z + xx * a, y
            m[8], m[9] = -x, -y
        else:
            m[0], m[1], m[2] = 1.0, 0.0, 0.0
            m[4], m[5], m[6] = 0.0, z, 0.0
            m[8], m[9] = 0.0, 0.0
        m[10] = z

    if "roll" in b_act:
        angle = evalFloat(b_act["roll"], kgf, 0.0)
        s = math.sin(angle)
        c = math.cos(angle)
        m00, m01 = m[0], m[1]
        m10, m11 = m[4], m[5]
        m20, m21 = m[8], m[9]
        m[0] = m00 * c + m01 * s
        m[1] = m01 * c - m00 * s
        m[4] = m10 * c + m11 * s
        m[5] = m11 * c - m10 * s
        m[8] = m20 * c + m21 * s
        m[9] = m21 * c - m20 * s

    if "scale" in b_act:
        sx, sy, sz = evalVec3(b_act["scale"], kgf, (1.0, 1.0, 1.0))
        m[0] *= sx; m[1] *= sy; m[2]  *= sz
        m[4] *= sx; m[5] *= sy; m[6]  *= sz
        m[8] *= sx; m[9] *= sy; m[10] *= sz

    return NoeMat43([
        NoeVec3([m[0], m[1], m[2]]),
        NoeVec3([m[4], m[5], m[6]]),
        NoeVec3([m[8], m[9], m[10]]),
        NoeVec3([m[3], m[7], m[11]])
    ])

def readVec3Track(bs, scale=1.0):
    cnt = bs.readUShort()
    track = []
    for _ in range(cnt):
        kf = bs.readUShort()
        x = bs.readShort() * scale
        y = bs.readShort() * scale
        z = bs.readShort() * scale
        track.append((kf, x, y, z))
    return track

def readRollTrack(bs):
    cnt = bs.readUShort()
    track = []
    for _ in range(cnt):
        kf = bs.readUShort()
        val = bs.readShort() * TO_RADIANS
        track.append((kf, val))
    return track

def loadMtraAnims(mtra_path, bones, local_bind_mats):
    if not mtra_path or not os.path.exists(mtra_path) or not bones:
        return []

    with open(mtra_path, "rb") as f:
        mdata = f.read()
    if len(mdata) < 28:
        return []

    bs = NoeBitStream(mdata)
    if bs.readUShort() != MTRA_HEADER:
        return []
    ver = bs.readUByte()
    pad = bs.readUByte()
    if pad != 0 or ver < 2 or ver > 5:
        return []

    num_actions = bs.readUShort()
    mtra_bones = bs.readUShort()
    if mtra_bones > len(bones):
        return []

    # Saltar transTypeCounts[8] (16 bytes) + dataSize (4 bytes)
    bs.seek(20, NOESEEK_REL)

    anims = []
    for act_idx in range(num_actions):
        keyframes = bs.readUShort()
        bone_actions = []
        max_key = 0

        for _ in range(mtra_bones):
            atype = bs.readUByte()
            b_act = {"type": atype}
            if atype == 0:
                m = [bs.readShort() for _ in range(12)]
                b_act["matrix"] = NoeMat43([
                    NoeVec3([m[0] / 4096.0, m[1] / 4096.0, m[2] / 4096.0]),
                    NoeVec3([m[4] / 4096.0, m[5] / 4096.0, m[6] / 4096.0]),
                    NoeVec3([m[8] / 4096.0, m[9] / 4096.0, m[10] / 4096.0]),
                    NoeVec3([float(m[3]), float(m[7]), float(m[11])])
                ])
            elif atype == 1:
                pass
            elif atype == 2:
                b_act["translate"] = readVec3Track(bs, 1.0)
                b_act["scale"]     = readVec3Track(bs, 1.0 / 4096.0)
                b_act["rotate"]    = readVec3Track(bs, 1.0)
                b_act["roll"]      = readRollTrack(bs)
            elif atype == 3:
                tx, ty, tz = float(bs.readShort()), float(bs.readShort()), float(bs.readShort())
                b_act["translate"] = [(0, tx, ty, tz)]
                b_act["rotate"]    = readVec3Track(bs, 1.0)
                b_act["roll"]      = [(0, bs.readShort() * TO_RADIANS)]
            elif atype == 4:
                b_act["rotate"]    = readVec3Track(bs, 1.0)
                b_act["roll"]      = readRollTrack(bs)
            elif atype == 5:
                b_act["rotate"]    = readVec3Track(bs, 1.0)
            elif atype == 6:
                b_act["translate"] = readVec3Track(bs, 1.0)
                b_act["rotate"]    = readVec3Track(bs, 1.0)
                b_act["roll"]      = readRollTrack(bs)
            else:
                noesis.doException("Tipo de hueso MTRA no soportado: %d" % atype)

            for tr_name in ("translate", "scale", "rotate", "roll"):
                if tr_name in b_act and b_act[tr_name]:
                    if b_act[tr_name][-1][0] > max_key:
                        max_key = b_act[tr_name][-1][0]

            bone_actions.append(b_act)

        if ver >= 5:
            dyn_cnt = bs.readUShort()
            bs.seek(dyn_cnt * 6, NOESEEK_REL)

        num_frames = max(keyframes, max_key + 1, 1)
        frame_mats = []
        for f_idx in range(num_frames):
            kgf = float(f_idx)
            for i in range(len(bones)):
                mat = local_bind_mats[i]
                if i < len(bone_actions):
                    mat = buildActionBoneMatrix(bone_actions[i], kgf) * mat
                frame_mats.append(mat)

        anims.append(NoeAnim("action_%02d" % act_idx, bones, num_frames, frame_mats, ANIM_FPS))

    return anims

def mbacLoadModel(data, mdlList):
    bs = NoeBitStream(data)
    raw_vertices, raw_normals, bones = [], [], []
    local_bind_mats = []

    magic = bs.readUShort()
    ver = bs.readUShort()
    if ver < 2 or ver > 5:
        noesis.doException("Version MBAC no soportada: %d" % ver)

    if ver > 3:
        vformat = bs.readUByte()
        nformat = bs.readUByte()
        pformat = bs.readUByte()
        bformat = bs.readUByte()
    else:
        vformat, nformat, pformat, bformat = 1, 0, 1, 1

    if bformat != 1:
        noesis.doException("boneFormat no soportado: %d" % bformat)

    num_vertices = bs.readUShort()
    num_polyt3   = bs.readUShort()
    num_polyt4   = bs.readUShort()
    num_bones    = bs.readUShort()

    if pformat < 3:
        num_polyf3, num_polyf4 = 0, 0
        num_textures, num_patterns, num_color = 1, 1, 0
    else:
        num_polyf3   = bs.readUShort()
        num_polyf4   = bs.readUShort()
        num_textures = bs.readUShort()
        num_patterns = bs.readUShort()
        num_color    = bs.readUShort()

    patterns = []
    if ver == 5:
        for _ in range(num_patterns):
            c3 = bs.readUShort()
            c4 = bs.readUShort()
            tex_counts = []
            for _ in range(num_textures):
                t3 = bs.readUShort()
                t4 = bs.readUShort()
                tex_counts.append((t3, t4))
            patterns.append(((c3, c4), tex_counts))
    else:
        patterns.append(((num_polyf3, num_polyf4), [(num_polyt3, num_polyt4)]))

    # 1. Vertices
    if vformat == 1:
        for _ in range(num_vertices):
            raw_vertices.append(NoeVec3([float(bs.readShort()), float(bs.readShort()), float(bs.readShort())]))
    elif vformat == 2:
        unp = Unpacker(bs)
        while len(raw_vertices) < num_vertices:
            header = unp.UBit(8)
            magnitude = MAGNITUDE[header >> 6]
            count = (header & 0x3F) + 1
            for _ in range(count):
                raw_vertices.append(NoeVec3([float(unp.Bit(magnitude)) for _ in range(3)]))
    else:
        noesis.doException("vertexFormat no soportado: %d" % vformat)

    # 2. Normales
    if nformat == 1:
        for _ in range(num_vertices):
            raw_normals.append(NoeVec3([bs.readShort() / 4096.0, bs.readShort() / 4096.0, bs.readShort() / 4096.0]))
    elif nformat == 2:
        unp = Unpacker(bs)
        while len(raw_normals) < num_vertices:
            x = unp.Bit(7)
            if x == -64:
                direction = unp.UBit(3)
                if direction < len(DIRECTION):
                    raw_normals.append(NoeVec3(DIRECTION[direction]))
                else:
                    raw_normals.append(NoeVec3([0.0, 0.0, 1.0]))
            else:
                fx = x / 64.0
                fy = unp.Bit(7) / 64.0
                z_negative = unp.UBit(1)
                rem = 1.0 - fx * fx - fy * fy
                fz = math.sqrt(rem) * (-1.0 if z_negative else 1.0) if rem > 0.0 else 0.0
                raw_normals.append(NoeVec3([fx, fy, fz]))
    elif nformat != 0:
        noesis.doException("normalFormat no soportado: %d" % nformat)

    # 3. Poligonos
    poly_c3_list, poly_c4_list = [], []
    poly_t3_list, poly_t4_list = [], []
    has_polyc = (num_polyf3 + num_polyf4) > 0
    has_polyt = (num_polyt3 + num_polyt4) > 0

    if pformat == 1:
        if has_polyt:
            for _ in range(num_polyt3):
                mat = bs.readUShort()
                a, b, c = bs.readUShort(), bs.readUShort(), bs.readUShort()
                uv = [bs.readUByte() for _ in range(6)]
                uvs_abc = [(uv[0] / UV_SCALE, uv[1] / UV_SCALE), (uv[2] / UV_SCALE, uv[3] / UV_SCALE), (uv[4] / UV_SCALE, uv[5] / UV_SCALE)]
                poly_t3_list.append((a, b, c, uvs_abc))

            for _ in range(num_polyt4):
                mat = bs.readUShort()
                a, b, c, d = bs.readUShort(), bs.readUShort(), bs.readUShort(), bs.readUShort()
                uv = [bs.readUByte() for _ in range(8)]
                uvs_abcd = [(uv[0] / UV_SCALE, uv[1] / UV_SCALE), (uv[2] / UV_SCALE, uv[3] / UV_SCALE), (uv[4] / UV_SCALE, uv[5] / UV_SCALE), (uv[6] / UV_SCALE, uv[7] / UV_SCALE)]
                poly_t4_list.append((a, b, c, d, uvs_abcd))

    elif pformat in (2, 3):
        unp = Unpacker(bs)
        if has_polyc:
            mat_bits = unp.UBit(8)
            vertex_index_bits = unp.UBit(8)
            color_bits = unp.UBit(8)
            color_id_bits = unp.UBit(8)
            unp.UBit(8)

            max_col = float((1 << color_bits) - 1) if color_bits > 0 else 255.0
            palette = []
            for _ in range(num_color):
                rgb = [unp.UBit(color_bits) / max_col for _ in range(3)]
                palette.append((rgb[0], rgb[1], rgb[2], 1.0))

            for _ in range(num_polyf3):
                mat = unp.UBit(mat_bits)
                a, b, c = [unp.UBit(vertex_index_bits) for _ in range(3)]
                color_id = unp.UBit(color_id_bits)
                col = palette[color_id] if color_id < len(palette) else (1.0, 1.0, 1.0, 1.0)
                poly_c3_list.append((a, b, c, col))

            for _ in range(num_polyf4):
                mat = unp.UBit(mat_bits)
                a, b, c, d = [unp.UBit(vertex_index_bits) for _ in range(4)]
                color_id = unp.UBit(color_id_bits)
                col = palette[color_id] if color_id < len(palette) else (1.0, 1.0, 1.0, 1.0)
                poly_c4_list.append((a, b, c, d, col))

        if has_polyt:
            if pformat == 2:
                mat_bits = unp.UBit(8)
                vertex_index_bits = unp.UBit(8)
                uv_bits = 7
            else:
                mat_bits = unp.UBit(8)
                vertex_index_bits = unp.UBit(8)
                uv_bits = unp.UBit(8)
                unp.UBit(8)

            for _ in range(num_polyt3):
                mat = unp.UBit(mat_bits)
                a, b, c = [unp.UBit(vertex_index_bits) for _ in range(3)]
                uv = [unp.UBit(uv_bits) for _ in range(6)]
                uvs_abc = [(uv[0] / UV_SCALE, uv[1] / UV_SCALE), (uv[2] / UV_SCALE, uv[3] / UV_SCALE), (uv[4] / UV_SCALE, uv[5] / UV_SCALE)]
                poly_t3_list.append((a, b, c, uvs_abc))

            for _ in range(num_polyt4):
                mat = unp.UBit(mat_bits)
                a, b, c, d = [unp.UBit(vertex_index_bits) for _ in range(4)]
                uv = [unp.UBit(uv_bits) for _ in range(8)]
                uvs_abcd = [(uv[0] / UV_SCALE, uv[1] / UV_SCALE), (uv[2] / UV_SCALE, uv[3] / UV_SCALE), (uv[4] / UV_SCALE, uv[5] / UV_SCALE), (uv[6] / UV_SCALE, uv[7] / UV_SCALE)]
                poly_t4_list.append((a, b, c, d, uvs_abcd))
    else:
        noesis.doException("polygonFormat no soportado: %d" % pformat)

    # 4. Huesos
    raw_weights = [None] * num_vertices
    bone_vertices_sum = 0

    for i in range(num_bones):
        bone_vertices = bs.readUShort()
        parent = bs.readShort()
        m = [bs.readShort() for _ in range(12)]

        vec1 = NoeVec3([m[0] / 4096.0, m[4] / 4096.0, m[8] / 4096.0])
        vec2 = NoeVec3([m[1] / 4096.0, m[5] / 4096.0, m[9] / 4096.0])
        vec3 = NoeVec3([m[2] / 4096.0, m[6] / 4096.0, m[10] / 4096.0])
        pos  = NoeVec3([float(m[3]), float(m[7]), float(m[11])])

        local_mtx = NoeMat43([vec1, vec2, vec3, pos])
        local_bind_mats.append(local_mtx)

        if parent != -1 and parent < len(bones):
            mtx = local_mtx * bones[parent].getMatrix()
        else:
            mtx = local_mtx

        bones.append(NoeBone(i, "bone_%d" % i, mtx, None, parent))

        rotMtx = NoeMat43([mtx[0], mtx[1], mtx[2], NoeVec3([0.0, 0.0, 0.0])])
        end_idx = min(bone_vertices_sum + bone_vertices, num_vertices)
        for x in range(bone_vertices_sum, end_idx):
            raw_vertices[x] = raw_vertices[x] * mtx
            if raw_normals:
                n = raw_normals[x] * rotMtx
                n_len = n.length()
                raw_normals[x] = (n / n_len) if n_len > 0.0 else n
            raw_weights[x] = NoeVertWeight([i], [1.0])

        bone_vertices_sum += bone_vertices

    # 5. Agrupar por patron / textura y construir mallas
    groups = {}
    group_order = []

    def add_corner(pat_idx, mat_name, corner):
        key = (pat_idx, mat_name)
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append(corner)

    c3_idx, c4_idx, t3_idx, t4_idx = 0, 0, 0, 0
    white = (1.0, 1.0, 1.0, 1.0)

    for pat_idx, ((cnt_c3, cnt_c4), tex_counts) in enumerate(patterns):
        for _ in range(cnt_c3):
            if c3_idx >= len(poly_c3_list):
                break
            a, b, c, col = poly_c3_list[c3_idx]
            c3_idx += 1
            for idx in (c, b, a):
                add_corner(pat_idx, "mat_flat", (idx, (0.0, 0.0), col))

        for _ in range(cnt_c4):
            if c4_idx >= len(poly_c4_list):
                break
            a, b, c, d, col = poly_c4_list[c4_idx]
            c4_idx += 1
            for idx in (c, b, a, d, b, c):
                add_corner(pat_idx, "mat_flat", (idx, (0.0, 0.0), col))

        for tex_idx, (cnt_t3, cnt_t4) in enumerate(tex_counts):
            mat_name = "default" if (num_textures == 1 and not has_polyc) else ("mat_tex_%d" % tex_idx)
            for _ in range(cnt_t3):
                if t3_idx >= len(poly_t3_list):
                    break
                a, b, c, uvs_abc = poly_t3_list[t3_idx]
                t3_idx += 1
                add_corner(pat_idx, mat_name, (c, uvs_abc[2], white))
                add_corner(pat_idx, mat_name, (b, uvs_abc[1], white))
                add_corner(pat_idx, mat_name, (a, uvs_abc[0], white))

            for _ in range(cnt_t4):
                if t4_idx >= len(poly_t4_list):
                    break
                a, b, c, d, uvs_abcd = poly_t4_list[t4_idx]
                t4_idx += 1
                add_corner(pat_idx, mat_name, (c, uvs_abcd[2], white))
                add_corner(pat_idx, mat_name, (b, uvs_abcd[1], white))
                add_corner(pat_idx, mat_name, (a, uvs_abcd[0], white))
                add_corner(pat_idx, mat_name, (d, uvs_abcd[3], white))
                add_corner(pat_idx, mat_name, (b, uvs_abcd[1], white))
                add_corner(pat_idx, mat_name, (c, uvs_abcd[2], white))

    src_path = noesis.getSelectedFile()
    tex_path = findTexturePath(src_path)
    mtra_path = findMtraPath(src_path)

    meshes, materials = [], []
    seen_mats = set()

    for pat_idx, mat_name in group_order:
        corners = groups[(pat_idx, mat_name)]
        vert_map = {}
        vertices, normals, uvs, colors, weights, faces = [], [], [], [], [], []
        use_colors = (mat_name == "mat_flat")

        for v_idx, uv, col in corners:
            if v_idx >= num_vertices:
                continue
            key = (v_idx, uv, col)
            new_idx = vert_map.get(key)
            if new_idx is None:
                new_idx = len(vertices)
                vert_map[key] = new_idx
                vertices.append(raw_vertices[v_idx])
                if raw_normals:
                    normals.append(raw_normals[v_idx])
                uvs.append(NoeVec3([uv[0], uv[1], 0.0]))
                if use_colors:
                    colors.append(NoeVec4(col))
                if bones:
                    w = raw_weights[v_idx]
                    weights.append(w if w is not None else NoeVertWeight([0], [1.0]))
            faces.append(new_idx)

        if not faces:
            continue

        if pat_idx == 0 and len(group_order) == 1:
            mesh_name = "mesh_0"
        elif pat_idx == 0:
            mesh_name = "mesh_%s" % mat_name
        else:
            mesh_name = "mesh_pat%d_%s" % (pat_idx, mat_name)

        mesh = NoeMesh(faces, vertices, mesh_name, mat_name)
        if weights:
            mesh.setWeights(weights)
        if uvs:
            mesh.setUVs(uvs)
        if normals:
            mesh.setNormals(normals)
        if use_colors and colors:
            mesh.setColors(colors)
        meshes.append(mesh)

        if mat_name not in seen_mats:
            seen_mats.add(mat_name)
            m_tex = "" if use_colors else tex_path
            materials.append(NoeMaterial(mat_name, m_tex))

    if not materials:
        materials.append(NoeMaterial("default", tex_path))

    mdl = NoeModel(meshes)
    if bones:
        mdl.setBones(bones)
        anims = loadMtraAnims(mtra_path, bones, local_bind_mats)
        if anims:
            mdl.setAnims(anims)
    mdl.setModelMaterials(NoeModelMaterials([], materials))
    mdlList.append(mdl)
    return 1


class Unpacker:
    def __init__(self, bs):
        self.bs = bs
        self.havebits = 0
        self.data = 0

    def UBit(self, nbits):
        while nbits > self.havebits:
            self.addbits()
        bits = self.data & ((1 << nbits) - 1)
        self.havebits -= nbits
        self.data >>= nbits
        return bits

    def Bit(self, nbits):
        value = self.UBit(nbits)
        if nbits > 0 and (value & (1 << (nbits - 1))):
            value -= (1 << nbits)
        return value

    def addbits(self):
        self.data |= self.bs.readUByte() << self.havebits
        self.havebits += 8