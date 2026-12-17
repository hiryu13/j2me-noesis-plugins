# M3G (JSR-184 Mobile 3D Graphics API) Importer for Noesis

from inc_noesis import *
import math
import os
import struct
import zlib

M3G_MAGIC = b"\xABJSR184\xBB\r\n\x1A\n"

OT_HEADER = 0
OT_ANIMATION_CONTROLLER = 1
OT_ANIMATION_TRACK = 2
OT_APPEARANCE = 3
OT_BACKGROUND = 4
OT_CAMERA = 5
OT_COMPOSITING_MODE = 6
OT_FOG = 7
OT_POLYGON_MODE = 8
OT_GROUP = 9
OT_IMAGE2D = 10
OT_TRIANGLE_STRIP_ARRAY = 11
OT_LIGHT = 12
OT_MATERIAL = 13
OT_MESH = 14
OT_MORPHING_MESH = 15
OT_SKINNED_MESH = 16
OT_TEXTURE2D = 17
OT_SPRITE3D = 18
OT_KEYFRAME_SEQUENCE = 19
OT_VERTEX_ARRAY = 20
OT_VERTEX_BUFFER = 21
OT_WORLD = 22
OT_EXTERNAL_REF = 255

COMP_ALPHA = 64
COMP_ALPHA_ADD = 65
COMP_MODULATE = 66
COMP_MODULATE_X2 = 67
COMP_REPLACE = 68

FOG_EXPONENTIAL = 80
FOG_LINEAR = 81

IMG_ALPHA = 96
IMG_LUMINANCE = 97
IMG_LUMINANCE_ALPHA = 98
IMG_RGB = 99
IMG_RGBA = 100

POLY_CULL_BACK = 160
POLY_CULL_FRONT = 161
POLY_CULL_NONE = 162
POLY_WINDING_CCW = 168
POLY_WINDING_CW = 169

KF_LINEAR = 176
KF_SLERP = 177
KF_SPLINE = 178
KF_SQUAD = 179
KF_STEP = 180

CAM_GENERIC = 48

ANIM_PROP_MORPH_WEIGHTS = 266
ANIM_PROP_ORIENTATION = 268
ANIM_PROP_SCALE = 270
ANIM_PROP_TRANSLATION = 275


def registerNoesisTypes():
    handle = noesis.register("JSR-184 Mobile 3D Graphics", ".m3g")
    noesis.setHandlerTypeCheck(handle, m3gCheckType)
    noesis.setHandlerLoadModel(handle, m3gLoadModel)
    return 1


def m3gCheckType(data):
    if len(data) < 12:
        return 0
    if data[:12] != M3G_MAGIC:
        return 0
    return 1


def readUTF8String(bs):
    out = bytearray()
    while bs.tell() < bs.getSize():
        b = bs.readUByte()
        if b == 0:
            break
        out.append(b)
    return out.decode("utf-8", "replace")


def readBool(bs):
    return bs.readUByte() != 0


def readColorRGB(bs):
    return (bs.readUByte(), bs.readUByte(), bs.readUByte())


def readColorRGBA(bs):
    return (bs.readUByte(), bs.readUByte(), bs.readUByte(), bs.readUByte())


def mat4Identity():
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4Mul(a, b):
    res = [[0.0, 0.0, 0.0, 0.0] for _ in range(4)]
    for i in range(4):
        ai0, ai1, ai2, ai3 = a[i]
        res[i][0] = ai0 * b[0][0] + ai1 * b[1][0] + ai2 * b[2][0] + ai3 * b[3][0]
        res[i][1] = ai0 * b[0][1] + ai1 * b[1][1] + ai2 * b[2][1] + ai3 * b[3][1]
        res[i][2] = ai0 * b[0][2] + ai1 * b[1][2] + ai2 * b[2][2] + ai3 * b[3][2]
        res[i][3] = ai0 * b[0][3] + ai1 * b[1][3] + ai2 * b[2][3] + ai3 * b[3][3]
    return res


def mat4TransposeFromFlat16(vals):
    return [
        [vals[0], vals[4], vals[8],  vals[12]],
        [vals[1], vals[5], vals[9],  vals[13]],
        [vals[2], vals[6], vals[10], vals[14]],
        [vals[3], vals[7], vals[11], vals[15]],
    ]


def quatToRowMat4(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 1e-8:
        qx /= n
        qy /= n
        qz /= n
        qw /= n
    else:
        return mat4Identity()

    # Conjugado para alinear con la convencion fila-vector de Noesis
    qx, qy, qz = -qx, -qy, -qz

    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    xw = qx * qw
    yw = qy * qw
    zw = qz * qw

    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy + zw),       2.0 * (xz - yw),       0.0],
        [2.0 * (xy - zw),       1.0 - 2.0 * (xx + zz), 2.0 * (yz + xw),       0.0],
        [2.0 * (xz + yw),       2.0 * (yz - xw),       1.0 - 2.0 * (xx + yy), 0.0],
        [0.0,                   0.0,                   0.0,                   1.0],
    ]


def axisAngleToRowMat4(angle_deg, ax, ay, az):
    if abs(angle_deg) < 1e-8:
        return mat4Identity()
    length = math.sqrt(ax * ax + ay * ay + az * az)
    if length < 1e-8:
        return mat4Identity()
    ax /= length
    ay /= length
    az /= length
    half = math.radians(angle_deg) * 0.5
    s = math.sin(half)
    c = math.cos(half)
    return quatToRowMat4(ax * s, ay * s, az * s, c)


def composeTRSRowMat4(trans, rot_mat4, scale, gen_mat4=None):
    m = gen_mat4 if gen_mat4 is not None else mat4Identity()
    sx, sy, sz = scale
    s_mat = [
        [sx,  0.0, 0.0, 0.0],
        [0.0, sy,  0.0, 0.0],
        [0.0, 0.0, sz,  0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    tx, ty, tz = trans
    t_mat = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [tx,  ty,  tz,  1.0],
    ]
    comp = mat4Mul(mat4Mul(s_mat, rot_mat4), t_mat)
    return mat4Mul(m, comp)


def m3gTransformableToRowMat4(obj):
    m = mat4Identity()
    if obj.get("hasGeneralTransform"):
        m = mat4TransposeFromFlat16(obj["generalTransform"])

    if obj.get("hasComponentTransform"):
        r_mat = axisAngleToRowMat4(obj["orientationAngle"], *obj["orientationAxis"])
        m = composeTRSRowMat4(obj["translation"], r_mat, obj["scale"], m)
    return m


def rowMat4ToNoeMat43(m):
    return NoeMat43((
        NoeVec3((m[0][0], m[0][1], m[0][2])),
        NoeVec3((m[1][0], m[1][1], m[1][2])),
        NoeVec3((m[2][0], m[2][1], m[2][2])),
        NoeVec3((m[3][0], m[3][1], m[3][2])),
    ))


def transformPointRow(m, x, y, z):
    nx = x * m[0][0] + y * m[1][0] + z * m[2][0] + m[3][0]
    ny = x * m[0][1] + y * m[1][1] + z * m[2][1] + m[3][1]
    nz = x * m[0][2] + y * m[1][2] + z * m[2][2] + m[3][2]
    return (nx, ny, nz)


def invert3x3Transpose(m):
    a00, a01, a02 = m[0][0], m[0][1], m[0][2]
    a10, a11, a12 = m[1][0], m[1][1], m[1][2]
    a20, a21, a22 = m[2][0], m[2][1], m[2][2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) < 1e-12:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    inv_det = 1.0 / det
    return (
        (c00 * inv_det, c01 * inv_det, c02 * inv_det),
        (c10 * inv_det, c11 * inv_det, c12 * inv_det),
        (c20 * inv_det, c21 * inv_det, c22 * inv_det),
    )


def transformNormalRow(inv_t, nx, ny, nz):
    rx = nx * inv_t[0][0] + ny * inv_t[1][0] + nz * inv_t[2][0]
    ry = nx * inv_t[0][1] + ny * inv_t[1][1] + nz * inv_t[2][1]
    rz = nx * inv_t[0][2] + ny * inv_t[1][2] + nz * inv_t[2][2]
    ln = math.sqrt(rx * rx + ry * ry + rz * rz)
    if ln > 1e-8:
        return (rx / ln, ry / ln, rz / ln)
    return (0.0, 1.0, 0.0)


def readObject3D(bs, obj):
    obj["userID"] = bs.readUInt()
    track_count = bs.readUInt()
    obj["animationTracks"] = [bs.readUInt() for _ in range(track_count)]
    param_count = bs.readUInt()
    params = {}
    for _ in range(param_count):
        pid = bs.readUInt()
        plen = bs.readUInt()
        params[pid] = bs.readBytes(plen)
    obj["userParameters"] = params


def readTransformable(bs, obj):
    readObject3D(bs, obj)
    has_comp = readBool(bs)
    obj["hasComponentTransform"] = has_comp
    if has_comp:
        obj["translation"] = (bs.readFloat(), bs.readFloat(), bs.readFloat())
        obj["scale"] = (bs.readFloat(), bs.readFloat(), bs.readFloat())
        obj["orientationAngle"] = bs.readFloat()
        obj["orientationAxis"] = (bs.readFloat(), bs.readFloat(), bs.readFloat())
    else:
        obj["translation"] = (0.0, 0.0, 0.0)
        obj["scale"] = (1.0, 1.0, 1.0)
        obj["orientationAngle"] = 0.0
        obj["orientationAxis"] = (0.0, 0.0, 1.0)

    has_gen = readBool(bs)
    obj["hasGeneralTransform"] = has_gen
    if has_gen:
        obj["generalTransform"] = [bs.readFloat() for _ in range(16)]
    else:
        obj["generalTransform"] = None


def readNode(bs, obj):
    readTransformable(bs, obj)
    obj["enableRendering"] = readBool(bs)
    obj["enablePicking"] = readBool(bs)
    obj["alphaFactor"] = bs.readUByte()
    obj["scope"] = bs.readUInt()
    has_align = readBool(bs)
    obj["hasAlignment"] = has_align
    if has_align:
        obj["zTarget"] = bs.readUByte()
        obj["yTarget"] = bs.readUByte()
        obj["zReference"] = bs.readUInt()
        obj["yReference"] = bs.readUInt()


def readMeshBase(bs, obj):
    readNode(bs, obj)
    obj["vertexBuffer"] = bs.readUInt()
    sub_count = bs.readUInt()
    submeshes = []
    for _ in range(sub_count):
        ib = bs.readUInt()
        app = bs.readUInt()
        submeshes.append((ib, app))
    obj["submeshes"] = submeshes


def parseM3GObject(obj_type, obj_bytes, base_dir=""):
    bs = NoeBitStream(obj_bytes)
    obj = {"type": obj_type}

    if obj_type == OT_HEADER:
        obj["versionMajor"] = bs.readUByte()
        obj["versionMinor"] = bs.readUByte()
        obj["hasExternalReferences"] = readBool(bs)
        obj["totalFileSize"] = bs.readUInt()
        obj["approximateContentSize"] = bs.readUInt()
        obj["authoringField"] = readUTF8String(bs)

    elif obj_type == OT_EXTERNAL_REF:
        uri = readUTF8String(bs)
        obj["uri"] = uri
        if base_dir and uri:
            local_name = os.path.basename(uri.replace("\\", "/"))
            candidate = os.path.join(base_dir, uri)
            if not os.path.exists(candidate):
                candidate = os.path.join(base_dir, local_name)
            if os.path.exists(candidate):
                obj["resolvedPath"] = candidate

    elif obj_type == OT_ANIMATION_CONTROLLER:
        readObject3D(bs, obj)
        obj["speed"] = bs.readFloat()
        obj["weight"] = bs.readFloat()
        obj["activeIntervalStart"] = bs.readInt()
        obj["activeIntervalEnd"] = bs.readInt()
        obj["referenceSequenceTime"] = bs.readFloat()
        obj["referenceWorldTime"] = bs.readInt()

    elif obj_type == OT_ANIMATION_TRACK:
        readObject3D(bs, obj)
        obj["keyframeSequence"] = bs.readUInt()
        obj["animationController"] = bs.readUInt()
        obj["propertyID"] = bs.readUInt()

    elif obj_type == OT_APPEARANCE:
        readObject3D(bs, obj)
        obj["layer"] = bs.readByte()
        obj["compositingMode"] = bs.readUInt()
        obj["fog"] = bs.readUInt()
        obj["polygonMode"] = bs.readUInt()
        obj["material"] = bs.readUInt()
        tex_count = bs.readUInt()
        obj["textures"] = [bs.readUInt() for _ in range(tex_count)]

    elif obj_type == OT_BACKGROUND:
        readObject3D(bs, obj)
        obj["backgroundColor"] = readColorRGBA(bs)
        obj["backgroundImage"] = bs.readUInt()
        obj["backgroundImageModeX"] = bs.readUByte()
        obj["backgroundImageModeY"] = bs.readUByte()
        obj["cropX"] = bs.readInt()
        obj["cropY"] = bs.readInt()
        obj["cropWidth"] = bs.readInt()
        obj["cropHeight"] = bs.readInt()
        obj["depthClearEnabled"] = readBool(bs)
        obj["colorClearEnabled"] = readBool(bs)

    elif obj_type == OT_CAMERA:
        readNode(bs, obj)
        proj = bs.readUByte()
        obj["projectionType"] = proj
        if proj == CAM_GENERIC:
            obj["projectionMatrix"] = [bs.readFloat() for _ in range(16)]
        else:
            obj["fovy"] = bs.readFloat()
            obj["aspectRatio"] = bs.readFloat()
            obj["near"] = bs.readFloat()
            obj["far"] = bs.readFloat()

    elif obj_type == OT_COMPOSITING_MODE:
        readObject3D(bs, obj)
        obj["depthTestEnabled"] = readBool(bs)
        obj["depthWriteEnabled"] = readBool(bs)
        obj["colorWriteEnabled"] = readBool(bs)
        obj["alphaWriteEnabled"] = readBool(bs)
        obj["blending"] = bs.readUByte()
        obj["alphaThreshold"] = bs.readUByte()
        obj["depthOffsetFactor"] = bs.readFloat()
        obj["depthOffsetUnits"] = bs.readFloat()

    elif obj_type == OT_FOG:
        readObject3D(bs, obj)
        obj["color"] = readColorRGB(bs)
        mode = bs.readUByte()
        obj["mode"] = mode
        if mode == FOG_EXPONENTIAL:
            obj["density"] = bs.readFloat()
        else:
            obj["near"] = bs.readFloat()
            obj["far"] = bs.readFloat()

    elif obj_type == OT_POLYGON_MODE:
        readObject3D(bs, obj)
        obj["culling"] = bs.readUByte()
        obj["shading"] = bs.readUByte()
        obj["winding"] = bs.readUByte()
        obj["twoSidedLightingEnabled"] = readBool(bs)
        obj["localCameraLightingEnabled"] = readBool(bs)
        obj["perspectiveCorrectionEnabled"] = readBool(bs)

    elif obj_type == OT_GROUP or obj_type == OT_WORLD:
        readNode(bs, obj)
        child_count = bs.readUInt()
        obj["children"] = [bs.readUInt() for _ in range(child_count)]
        if obj_type == OT_WORLD:
            obj["activeCamera"] = bs.readUInt()
            obj["background"] = bs.readUInt()

    elif obj_type == OT_IMAGE2D:
        readObject3D(bs, obj)
        obj["format"] = bs.readUByte()
        is_mutable = readBool(bs)
        obj["isMutable"] = is_mutable
        obj["width"] = bs.readUInt()
        obj["height"] = bs.readUInt()
        if not is_mutable:
            pal_len = bs.readUInt()
            obj["palette"] = bs.readBytes(pal_len) if pal_len > 0 else b""
            pix_len = bs.readUInt()
            obj["pixels"] = bs.readBytes(pix_len) if pix_len > 0 else b""
        else:
            obj["palette"] = b""
            obj["pixels"] = b""

    elif obj_type == OT_TRIANGLE_STRIP_ARRAY:
        readObject3D(bs, obj)
        encoding = bs.readUByte()
        obj["encoding"] = encoding
        if encoding == 0:
            obj["startIndex"] = bs.readUInt()
            obj["indices"] = None
        elif encoding == 1:
            obj["startIndex"] = bs.readUByte()
            obj["indices"] = None
        elif encoding == 2:
            obj["startIndex"] = bs.readUShort()
            obj["indices"] = None
        elif encoding == 128:
            cnt = bs.readUInt()
            obj["indices"] = [bs.readUInt() for _ in range(cnt)]
            obj["startIndex"] = 0
        elif encoding == 129:
            cnt = bs.readUInt()
            obj["indices"] = list(bs.readBytes(cnt))
            obj["startIndex"] = 0
        elif encoding == 130:
            cnt = bs.readUInt()
            obj["indices"] = list(struct.unpack("<%dH" % cnt, bs.readBytes(cnt * 2))) if cnt > 0 else []
            obj["startIndex"] = 0
        else:
            raise ValueError("Encoding no soportado en TriangleStripArray: %d" % encoding)
        strip_cnt = bs.readUInt()
        obj["stripLengths"] = [bs.readUInt() for _ in range(strip_cnt)]

    elif obj_type == OT_LIGHT:
        readNode(bs, obj)
        obj["attenuationConstant"] = bs.readFloat()
        obj["attenuationLinear"] = bs.readFloat()
        obj["attenuationQuadratic"] = bs.readFloat()
        obj["color"] = readColorRGB(bs)
        obj["mode"] = bs.readUByte()
        obj["intensity"] = bs.readFloat()
        obj["spotAngle"] = bs.readFloat()
        obj["spotExponent"] = bs.readFloat()

    elif obj_type == OT_MATERIAL:
        readObject3D(bs, obj)
        obj["ambientColor"] = readColorRGB(bs)
        obj["diffuseColor"] = readColorRGBA(bs)
        obj["emissiveColor"] = readColorRGB(bs)
        obj["specularColor"] = readColorRGB(bs)
        obj["shininess"] = bs.readFloat()
        obj["vertexColorTrackingEnabled"] = readBool(bs)

    elif obj_type == OT_MESH:
        readMeshBase(bs, obj)

    elif obj_type == OT_MORPHING_MESH:
        readMeshBase(bs, obj)
        target_cnt = bs.readUInt()
        targets = []
        for _ in range(target_cnt):
            targets.append((bs.readUInt(), bs.readFloat()))
        obj["morphTargets"] = targets

    elif obj_type == OT_SKINNED_MESH:
        readMeshBase(bs, obj)
        obj["skeleton"] = bs.readUInt()
        ref_cnt = bs.readUInt()
        refs = []
        for _ in range(ref_cnt):
            t_node = bs.readUInt()
            first_v = bs.readUInt()
            v_cnt = bs.readUInt()
            weight = bs.readInt()
            refs.append((t_node, first_v, v_cnt, weight))
        obj["transformReferences"] = refs

    elif obj_type == OT_TEXTURE2D:
        readTransformable(bs, obj)
        obj["image"] = bs.readUInt()
        obj["blendColor"] = readColorRGB(bs)
        obj["blending"] = bs.readUByte()
        obj["wrappingS"] = bs.readUByte()
        obj["wrappingT"] = bs.readUByte()
        obj["levelFilter"] = bs.readUByte()
        obj["imageFilter"] = bs.readUByte()

    elif obj_type == OT_SPRITE3D:
        readNode(bs, obj)
        obj["image"] = bs.readUInt()
        obj["appearance"] = bs.readUInt()
        obj["isScaled"] = readBool(bs)
        obj["cropX"] = bs.readInt()
        obj["cropY"] = bs.readInt()
        obj["cropWidth"] = bs.readInt()
        obj["cropHeight"] = bs.readInt()

    elif obj_type == OT_KEYFRAME_SEQUENCE:
        readObject3D(bs, obj)
        obj["interpolation"] = bs.readUByte()
        obj["repeatMode"] = bs.readUByte()
        encoding = bs.readUByte()
        obj["encoding"] = encoding
        obj["duration"] = bs.readUInt()
        obj["validRangeFirst"] = bs.readUInt()
        obj["validRangeLast"] = bs.readUInt()
        comp_cnt = bs.readUInt()
        kf_cnt = bs.readUInt()
        obj["componentCount"] = comp_cnt
        obj["keyframeCount"] = kf_cnt

        keyframes = []
        if encoding == 0:
            for _ in range(kf_cnt):
                t = bs.readUInt()
                vec = [bs.readFloat() for _ in range(comp_cnt)]
                keyframes.append((t, vec))
        elif encoding == 1:
            bias = [bs.readFloat() for _ in range(comp_cnt)]
            scale = [bs.readFloat() for _ in range(comp_cnt)]
            for _ in range(kf_cnt):
                t = bs.readUInt()
                raw = bs.readBytes(comp_cnt)
                vec = [bias[c] + scale[c] * (raw[c] / 255.0) for c in range(comp_cnt)]
                keyframes.append((t, vec))
        elif encoding == 2:
            bias = [bs.readFloat() for _ in range(comp_cnt)]
            scale = [bs.readFloat() for _ in range(comp_cnt)]
            for _ in range(kf_cnt):
                t = bs.readUInt()
                raw = struct.unpack("<%dH" % comp_cnt, bs.readBytes(comp_cnt * 2))
                vec = [bias[c] + scale[c] * (raw[c] / 65535.0) for c in range(comp_cnt)]
                keyframes.append((t, vec))
        else:
            raise ValueError("Encoding no soportado en KeyframeSequence: %d" % encoding)
        obj["keyframes"] = keyframes

    elif obj_type == OT_VERTEX_ARRAY:
        readObject3D(bs, obj)
        comp_size = bs.readUByte()
        comp_cnt = bs.readUByte()
        encoding = bs.readUByte()
        vtx_cnt = bs.readUShort()
        obj["componentSize"] = comp_size
        obj["componentCount"] = comp_cnt
        obj["encoding"] = encoding
        obj["vertexCount"] = vtx_cnt

        total = vtx_cnt * comp_cnt
        raw_unsigned = []
        if comp_size == 1:
            raw_bytes = bs.readBytes(total)
            if encoding == 0:
                raw_unsigned = list(raw_bytes)
            elif encoding == 1:
                acc = [0] * comp_cnt
                raw_unsigned = [0] * total
                for v in range(vtx_cnt):
                    base = v * comp_cnt
                    for c in range(comp_cnt):
                        acc[c] = (acc[c] + raw_bytes[base + c]) & 0xFF
                        raw_unsigned[base + c] = acc[c]
            else:
                raise ValueError("Encoding no soportado en VertexArray: %d" % encoding)
        elif comp_size == 2:
            vals = struct.unpack("<%dH" % total, bs.readBytes(total * 2)) if total > 0 else ()
            if encoding == 0:
                raw_unsigned = list(vals)
            elif encoding == 1:
                acc = [0] * comp_cnt
                raw_unsigned = [0] * total
                for v in range(vtx_cnt):
                    base = v * comp_cnt
                    for c in range(comp_cnt):
                        acc[c] = (acc[c] + vals[base + c]) & 0xFFFF
                        raw_unsigned[base + c] = acc[c]
            else:
                raise ValueError("Encoding no soportado en VertexArray: %d" % encoding)
        else:
            raise ValueError("componentSize invalido en VertexArray: %d" % comp_size)

        obj["rawUnsigned"] = raw_unsigned

    elif obj_type == OT_VERTEX_BUFFER:
        readObject3D(bs, obj)
        obj["defaultColor"] = readColorRGBA(bs)
        obj["positions"] = bs.readUInt()
        obj["positionBias"] = (bs.readFloat(), bs.readFloat(), bs.readFloat())
        obj["positionScale"] = bs.readFloat()
        obj["normals"] = bs.readUInt()
        obj["colors"] = bs.readUInt()
        uv_cnt = bs.readUInt()
        texcoords = []
        for _ in range(uv_cnt):
            arr_idx = bs.readUInt()
            bias = (bs.readFloat(), bs.readFloat(), bs.readFloat())
            scale = bs.readFloat()
            texcoords.append((arr_idx, bias, scale))
        obj["texcoordArrays"] = texcoords

    else:
        raise ValueError("ObjectType M3G desconocido o reservado: %d" % obj_type)

    return obj


def parseM3GStream(data, base_dir=""):
    if len(data) < 12 or data[:12] != M3G_MAGIC:
        return [None]

    bs = NoeBitStream(data)
    bs.seek(12, NOESEEK_ABS)
    objects = [None]

    while bs.tell() + 9 <= bs.getSize():
        comp_scheme = bs.readUByte()
        total_sec_len = bs.readUInt()
        uncomp_len = bs.readUInt()

        if total_sec_len < 13:
            break

        payload_len = total_sec_len - 13
        if bs.tell() + payload_len + 4 > bs.getSize():
            payload_len = max(0, bs.getSize() - bs.tell() - 4)

        sec_payload = bs.readBytes(payload_len)
        if bs.tell() + 4 <= bs.getSize():
            bs.readUInt()

        if comp_scheme == 1 and payload_len > 0:
            sec_data = zlib.decompress(sec_payload)
        elif comp_scheme == 0:
            sec_data = sec_payload
        else:
            raise ValueError("CompressionScheme M3G invalido: %d" % comp_scheme)

        sbs = NoeBitStream(sec_data)
        sec_limit = len(sec_data) if uncomp_len == 0 else min(len(sec_data), uncomp_len)

        while sbs.tell() + 5 <= sec_limit:
            obj_type = sbs.readUByte()
            obj_len = sbs.readUInt()
            obj_start = sbs.tell()
            if obj_start + obj_len > len(sec_data):
                break
            obj_bytes = sbs.readBytes(obj_len)
            parsed = parseM3GObject(obj_type, obj_bytes, base_dir)
            parsed["_index"] = len(objects)
            objects.append(parsed)

    for idx in range(1, len(objects)):
        obj = objects[idx]
        if obj and obj["type"] == OT_EXTERNAL_REF and "resolvedPath" in obj:
            ext_path = obj["resolvedPath"]
            ext_low = ext_path.lower()
            try:
                with open(ext_path, "rb") as f:
                    ext_data = f.read()
                if ext_low.endswith(".png"):
                    tex = rapi.loadTexByHandler(ext_data, ".png")
                    if tex is not None:
                        rgba = rapi.imageGetTexRGBA(tex)
                        objects[idx] = {
                            "type": OT_IMAGE2D,
                            "_index": idx,
                            "format": IMG_RGBA,
                            "isMutable": False,
                            "width": tex.width,
                            "height": tex.height,
                            "palette": b"",
                            "pixels": rgba,
                            "userID": 0,
                            "animationTracks": [],
                            "userParameters": {},
                        }
                elif ext_low.endswith(".m3g"):
                    ext_objs = parseM3GStream(ext_data, os.path.dirname(ext_path))
                    if len(ext_objs) > 1:
                        objects[idx] = ext_objs[-1]
            except Exception:
                pass

    return objects


def decodeImage2DToRGBA(img_obj, tex_name):
    w = img_obj["width"]
    h = img_obj["height"]
    fmt = img_obj["format"]
    pal = img_obj["palette"]
    pix = img_obj["pixels"]

    if w <= 0 or h <= 0 or not pix:
        return None

    bpp_map = {
        IMG_ALPHA: 1,
        IMG_LUMINANCE: 1,
        IMG_LUMINANCE_ALPHA: 2,
        IMG_RGB: 3,
        IMG_RGBA: 4,
    }
    bpp = bpp_map.get(fmt)
    if bpp is None:
        return None

    if pal:
        num_entries = len(pal) // bpp
        rgba_lut = [b"\x00\x00\x00\xFF"] * 256
        for i in range(min(256, num_entries)):
            off = i * bpp
            if fmt == IMG_ALPHA:
                rgba_lut[i] = bytes((255, 255, 255, pal[off]))
            elif fmt == IMG_LUMINANCE:
                l = pal[off]
                rgba_lut[i] = bytes((l, l, l, 255))
            elif fmt == IMG_LUMINANCE_ALPHA:
                l = pal[off]
                a = pal[off + 1]
                rgba_lut[i] = bytes((l, l, l, a))
            elif fmt == IMG_RGB:
                rgba_lut[i] = bytes((pal[off], pal[off + 1], pal[off + 2], 255))
            elif fmt == IMG_RGBA:
                rgba_lut[i] = bytes((pal[off], pal[off + 1], pal[off + 2], pal[off + 3]))

        out = bytearray(w * h * 4)
        limit = min(w * h, len(pix))
        for p in range(limit):
            out[p * 4:p * 4 + 4] = rgba_lut[pix[p]]
        return NoeTexture(tex_name, w, h, bytes(out), noesis.NOESISTEX_RGBA32)

    num_px = w * h
    if fmt == IMG_RGBA and len(pix) >= num_px * 4:
        return NoeTexture(tex_name, w, h, pix[:num_px * 4], noesis.NOESISTEX_RGBA32)

    out = bytearray(num_px * 4)
    limit = min(num_px, len(pix) // bpp)
    if fmt == IMG_ALPHA:
        for p in range(limit):
            o = p * 4
            out[o] = 255; out[o + 1] = 255; out[o + 2] = 255; out[o + 3] = pix[p]
    elif fmt == IMG_LUMINANCE:
        for p in range(limit):
            l = pix[p]
            o = p * 4
            out[o] = l; out[o + 1] = l; out[o + 2] = l; out[o + 3] = 255
    elif fmt == IMG_LUMINANCE_ALPHA:
        for p in range(limit):
            l = pix[p * 2]; a = pix[p * 2 + 1]
            o = p * 4
            out[o] = l; out[o + 1] = l; out[o + 2] = l; out[o + 3] = a
    elif fmt == IMG_RGB:
        for p in range(limit):
            s = p * 3; o = p * 4
            out[o] = pix[s]; out[o + 1] = pix[s + 1]; out[o + 2] = pix[s + 2]; out[o + 3] = 255

    return NoeTexture(tex_name, w, h, bytes(out), noesis.NOESISTEX_RGBA32)


def vertexArrayToSigned(va_obj):
    raw = va_obj["rawUnsigned"]
    if va_obj["componentSize"] == 1:
        return [v - 256 if v >= 128 else v for v in raw]
    return [v - 65536 if v >= 32768 else v for v in raw]


def decodePositions(objects, vb, world_mat):
    pos_idx = vb["positions"]
    if pos_idx <= 0 or pos_idx >= len(objects):
        return None, 0
    va = objects[pos_idx]
    if not va or va["type"] != OT_VERTEX_ARRAY:
        return None, 0

    vc = va["vertexCount"]
    cc = va["componentCount"]
    signed = vertexArrayToSigned(va)
    bx, by, bz = vb["positionBias"]
    scale = vb["positionScale"]

    out = bytearray(vc * 12)
    for v in range(vc):
        base = v * cc
        x = bx + scale * signed[base]
        y = by + scale * signed[base + 1] if cc > 1 else by
        z = bz + scale * signed[base + 2] if cc > 2 else bz
        tx, ty, tz = transformPointRow(world_mat, x, y, z)
        struct.pack_into("<3f", out, v * 12, tx, ty, tz)
    return bytes(out), vc


def decodeNormals(objects, vb, inv_t_mat):
    nrm_idx = vb["normals"]
    if nrm_idx <= 0 or nrm_idx >= len(objects):
        return None
    va = objects[nrm_idx]
    if not va or va["type"] != OT_VERTEX_ARRAY:
        return None

    vc = va["vertexCount"]
    cc = va["componentCount"]
    signed = vertexArrayToSigned(va)
    denom = 127.0 if va["componentSize"] == 1 else 32767.0

    out = bytearray(vc * 12)
    for v in range(vc):
        base = v * cc
        nx = signed[base] / denom
        ny = (signed[base + 1] / denom) if cc > 1 else 0.0
        nz = (signed[base + 2] / denom) if cc > 2 else 0.0
        rx, ry, rz = transformNormalRow(inv_t_mat, nx, ny, nz)
        struct.pack_into("<3f", out, v * 12, rx, ry, rz)
    return bytes(out)


def decodeColors(objects, vb):
    clr_idx = vb["colors"]
    if clr_idx <= 0 or clr_idx >= len(objects):
        return None
    va = objects[clr_idx]
    if not va or va["type"] != OT_VERTEX_ARRAY:
        return None

    vc = va["vertexCount"]
    cc = va["componentCount"]
    raw = va["rawUnsigned"]
    denom = 255.0 if va["componentSize"] == 1 else 65535.0

    out = bytearray(vc * 16)
    for v in range(vc):
        base = v * cc
        r = raw[base] / denom
        g = (raw[base + 1] / denom) if cc > 1 else r
        b = (raw[base + 2] / denom) if cc > 2 else r
        a = (raw[base + 3] / denom) if cc > 3 else 1.0
        struct.pack_into("<4f", out, v * 16, r, g, b, a)
    return bytes(out)


def decodeUVs(objects, tc_entry, tex_mat=None):
    arr_idx, bias, scale = tc_entry
    if arr_idx <= 0 or arr_idx >= len(objects):
        return None
    va = objects[arr_idx]
    if not va or va["type"] != OT_VERTEX_ARRAY:
        return None

    vc = va["vertexCount"]
    cc = va["componentCount"]
    signed = vertexArrayToSigned(va)
    bx, by, _ = bias

    out = bytearray(vc * 8)
    for v in range(vc):
        base = v * cc
        u = bx + scale * signed[base]
        vv = by + scale * signed[base + 1] if cc > 1 else by
        if tex_mat is not None:
            u, vv, _ = transformPointRow(tex_mat, u, vv, 0.0)
        struct.pack_into("<2f", out, v * 8, u, vv)
    return bytes(out)


def decodeTriangleStripArray(ib_obj, cw_winding=False):
    strips = ib_obj["stripLengths"]
    explicit = ib_obj["indices"]
    start_idx = ib_obj["startIndex"]
    use_cw = not cw_winding

    tris = []
    cursor = 0
    for slen in strips:
        if slen < 3:
            cursor += slen
            continue
        if explicit is not None:
            if cursor + slen > len(explicit):
                break
            seq = explicit[cursor:cursor + slen]
        else:
            seq = [start_idx + cursor + k for k in range(slen)]
        cursor += slen

        for i in range(slen - 2):
            i0 = seq[i]
            i1 = seq[i + 1]
            i2 = seq[i + 2]
            if i0 == i1 or i1 == i2 or i0 == i2:
                continue
            if (i & 1) == 0:
                a, b, c = i0, i1, i2
            else:
                a, b, c = i1, i0, i2
            if use_cw:
                tris.extend((a, c, b))
            else:
                tris.extend((a, b, c))

    if not tris:
        return b"", 0
    return struct.pack("<%dI" % len(tris), *tris), len(tris)


def getObj(objects, idx, expected_types=None):
    if idx <= 0 or idx >= len(objects):
        return None
    obj = objects[idx]
    if not obj:
        return None
    if expected_types is not None and obj["type"] not in expected_types:
        return None
    return obj


def buildSceneAndAnimations(objects):
    tex_list = []
    img_idx_to_tex_name = {}
    for idx in range(1, len(objects)):
        obj = objects[idx]
        if obj and obj["type"] == OT_IMAGE2D:
            tname = "m3g_tex_%03d" % idx
            ntex = decodeImage2DToRGBA(obj, tname)
            if ntex is not None:
                tex_list.append(ntex)
                img_idx_to_tex_name[idx] = tname

    mat_list = []
    app_idx_to_mat_info = {}
    for idx in range(1, len(objects)):
        obj = objects[idx]
        if not obj or obj["type"] != OT_APPEARANCE:
            continue

        mat_name = "m3g_mat_%03d" % idx
        tex_name = ""
        tex0_mat = None
        if obj["textures"]:
            t2d = getObj(objects, obj["textures"][0], (OT_TEXTURE2D,))
            if t2d:
                tex_name = img_idx_to_tex_name.get(t2d["image"], "")
                if t2d["hasComponentTransform"] or t2d["hasGeneralTransform"]:
                    tex0_mat = m3gTransformableToRowMat4(t2d)

        nmat = NoeMaterial(mat_name, tex_name)

        m3g_mat = getObj(objects, obj["material"], (OT_MATERIAL,))
        if m3g_mat:
            dr, dg, db, da = m3g_mat["diffuseColor"]
            nmat.setDiffuseColor(NoeVec4((dr / 255.0, dg / 255.0, db / 255.0, da / 255.0)))
            sr, sg, sb = m3g_mat["specularColor"]
            nmat.setSpecularColor(NoeVec4((sr / 255.0, sg / 255.0, sb / 255.0, max(1.0, m3g_mat["shininess"]))))

        cw_winding = False
        pmode = getObj(objects, obj["polygonMode"], (OT_POLYGON_MODE,))
        if pmode:
            if pmode["culling"] == POLY_CULL_NONE:
                nmat.setFlags(noesis.NMATFLAG_TWOSIDED, 1)
            if pmode["winding"] == POLY_WINDING_CW:
                cw_winding = True
            if pmode["culling"] == POLY_CULL_FRONT:
                cw_winding = not cw_winding

        cmode = getObj(objects, obj["compositingMode"], (OT_COMPOSITING_MODE,))
        if cmode:
            bl = cmode["blending"]
            if bl == COMP_ALPHA:
                nmat.setBlendMode("GL_SRC_ALPHA", "GL_ONE_MINUS_SRC_ALPHA")
            elif bl == COMP_ALPHA_ADD:
                nmat.setBlendMode("GL_SRC_ALPHA", "GL_ONE")
            elif bl == COMP_MODULATE:
                nmat.setBlendMode("GL_DST_COLOR", "GL_ZERO")
            elif bl == COMP_MODULATE_X2:
                nmat.setBlendMode("GL_DST_COLOR", "GL_SRC_COLOR")
            if cmode["alphaThreshold"] > 0:
                nmat.setAlphaTest(cmode["alphaThreshold"] / 255.0)

        mat_list.append(nmat)
        app_idx_to_mat_info[idx] = (mat_name, cw_winding, tex0_mat)

    default_mat_name = "m3g_default_mat"
    if not mat_list:
        mat_list.append(NoeMaterial(default_mat_name, ""))

    parent_map = {}
    node_types = (OT_WORLD, OT_GROUP, OT_MESH, OT_MORPHING_MESH, OT_SKINNED_MESH, OT_CAMERA, OT_LIGHT, OT_SPRITE3D)
    for idx in range(1, len(objects)):
        obj = objects[idx]
        if not obj:
            continue
        if obj["type"] in (OT_GROUP, OT_WORLD):
            for ch in obj["children"]:
                if ch > 0 and ch not in parent_map:
                    parent_map[ch] = idx
        elif obj["type"] == OT_SKINNED_MESH:
            sk = obj["skeleton"]
            if sk > 0 and sk not in parent_map:
                parent_map[sk] = idx

    worlds = [idx for idx in range(1, len(objects)) if objects[idx] and objects[idx]["type"] == OT_WORLD]
    if worlds:
        roots = worlds
    else:
        roots = [
            idx for idx in range(1, len(objects))
            if objects[idx] and objects[idx]["type"] in node_types and idx not in parent_map
        ]

    ordered_nodes = []
    visited = set()
    world_mats = {}

    def traverseGraph(node_idx, parent_world):
        if node_idx <= 0 or node_idx >= len(objects) or node_idx in visited:
            return
        node = objects[node_idx]
        if not node or node["type"] not in node_types:
            return
        visited.add(node_idx)
        ordered_nodes.append(node_idx)

        local_m = m3gTransformableToRowMat4(node)
        w_m = mat4Mul(local_m, parent_world)
        world_mats[node_idx] = w_m

        if node["type"] in (OT_GROUP, OT_WORLD):
            for ch in node["children"]:
                traverseGraph(ch, w_m)
        elif node["type"] == OT_SKINNED_MESH:
            if node["skeleton"] > 0:
                traverseGraph(node["skeleton"], w_m)

    ident = mat4Identity()
    for r in roots:
        traverseGraph(r, ident)

    for idx in range(1, len(objects)):
        if idx not in visited and objects[idx] and objects[idx]["type"] in (OT_MESH, OT_MORPHING_MESH, OT_SKINNED_MESH):
            traverseGraph(idx, ident)

    has_skin = any(objects[i]["type"] == OT_SKINNED_MESH for i in ordered_nodes)
    has_node_anim = False
    for i in ordered_nodes:
        for tr_idx in objects[i].get("animationTracks", []):
            tr = getObj(objects, tr_idx, (OT_ANIMATION_TRACK,))
            if tr and tr["propertyID"] in (ANIM_PROP_TRANSLATION, ANIM_PROP_ORIENTATION, ANIM_PROP_SCALE):
                has_node_anim = True
                break
        if has_node_anim:
            break

    bones = []
    node_to_bone = {}
    if has_skin or has_node_anim:
        for b_idx, n_idx in enumerate(ordered_nodes):
            node_to_bone[n_idx] = b_idx
            node = objects[n_idx]
            local_m43 = rowMat4ToNoeMat43(m3gTransformableToRowMat4(node))
            p_node = parent_map.get(n_idx, 0)
            p_bone = node_to_bone.get(p_node, -1)
            b_name = "node_%03d" % n_idx
            if node["userID"] != 0:
                b_name = "node_%03d_id%d" % (n_idx, node["userID"])
            bones.append(NoeBone(b_idx, b_name, local_m43, None, p_bone))
        bones = rapi.multiplyBones(bones)

    anims = []
    if bones:
        ctrl_tracks = {}
        for n_idx in ordered_nodes:
            b_idx = node_to_bone[n_idx]
            for tr_idx in objects[n_idx].get("animationTracks", []):
                tr = getObj(objects, tr_idx, (OT_ANIMATION_TRACK,))
                if not tr:
                    continue
                if tr["propertyID"] not in (ANIM_PROP_TRANSLATION, ANIM_PROP_ORIENTATION, ANIM_PROP_SCALE):
                    continue
                kfs = getObj(objects, tr["keyframeSequence"], (OT_KEYFRAME_SEQUENCE,))
                if not kfs or not kfs["keyframes"]:
                    continue
                c_idx = tr["animationController"]
                ctrl_tracks.setdefault(c_idx, {}).setdefault(b_idx, {})[tr["propertyID"]] = kfs

        for c_idx, bone_map in sorted(ctrl_tracks.items()):
            max_t = 0
            for b_idx, props in bone_map.items():
                for kfs in props.values():
                    if kfs["keyframes"]:
                        max_t = max(max_t, kfs["keyframes"][-1][0], kfs["duration"])

            ctrl = getObj(objects, c_idx, (OT_ANIMATION_CONTROLLER,))
            speed = ctrl["speed"] if (ctrl and ctrl["speed"] > 0.0) else 1.0
            time_div = (15.0 if max_t <= 250 else 1000.0) * speed

            kf_bones = []
            for b_idx, props in sorted(bone_map.items()):
                kfb = NoeKeyFramedBone(b_idx)
                if ANIM_PROP_TRANSLATION in props:
                    kfs = props[ANIM_PROP_TRANSLATION]
                    interp = noesis.NOEKF_INTERPOLATE_NEAREST if kfs["interpolation"] == KF_STEP else noesis.NOEKF_INTERPOLATE_LINEAR
                    t_vals = []
                    for t_raw, vec in kfs["keyframes"]:
                        vx = vec[0] if len(vec) > 0 else 0.0
                        vy = vec[1] if len(vec) > 1 else 0.0
                        vz = vec[2] if len(vec) > 2 else 0.0
                        t_vals.append(NoeKeyFramedValue(t_raw / time_div, NoeVec3((vx, vy, vz))))
                    kfb.setTranslation(t_vals, noesis.NOEKF_TRANSLATION_VECTOR_3, interp)

                if ANIM_PROP_ORIENTATION in props:
                    kfs = props[ANIM_PROP_ORIENTATION]
                    interp = noesis.NOEKF_INTERPOLATE_NEAREST if kfs["interpolation"] == KF_STEP else noesis.NOEKF_INTERPOLATE_LINEAR
                    r_vals = []
                    for t_raw, vec in kfs["keyframes"]:
                        qx = vec[0] if len(vec) > 0 else 0.0
                        qy = vec[1] if len(vec) > 1 else 0.0
                        qz = vec[2] if len(vec) > 2 else 0.0
                        qw = vec[3] if len(vec) > 3 else 1.0
                        r_vals.append(NoeKeyFramedValue(t_raw / time_div, NoeQuat((-qx, -qy, -qz, qw))))
                    kfb.setRotation(r_vals, noesis.NOEKF_ROTATION_QUATERNION_4, interp)

                if ANIM_PROP_SCALE in props:
                    kfs = props[ANIM_PROP_SCALE]
                    interp = noesis.NOEKF_INTERPOLATE_NEAREST if kfs["interpolation"] == KF_STEP else noesis.NOEKF_INTERPOLATE_LINEAR
                    s_vals = []
                    for t_raw, vec in kfs["keyframes"]:
                        sx = vec[0] if len(vec) > 0 else 1.0
                        sy = vec[1] if len(vec) > 1 else sx
                        sz = vec[2] if len(vec) > 2 else sx
                        s_vals.append(NoeKeyFramedValue(t_raw / time_div, NoeVec3((sx, sy, sz))))
                    kfb.setScale(s_vals, noesis.NOEKF_SCALE_VECTOR_3, interp)

                kf_bones.append(kfb)

            if kf_bones:
                anim_name = "anim_%03d" % c_idx
                anims.append(NoeKeyFramedAnim(anim_name, bones, kf_bones, 30.0))

    ctx = rapi.rpgCreateContext()
    mesh_count = 0

    for n_idx in ordered_nodes:
        node = objects[n_idx]
        if node["type"] not in (OT_MESH, OT_MORPHING_MESH, OT_SKINNED_MESH):
            continue

        vb = getObj(objects, node["vertexBuffer"], (OT_VERTEX_BUFFER,))
        if not vb:
            continue

        w_mat = world_mats.get(n_idx, ident)
        inv_t = invert3x3Transpose(w_mat)

        pos_buf, vtx_count = decodePositions(objects, vb, w_mat)
        if not pos_buf or vtx_count <= 0:
            continue

        nrm_buf = decodeNormals(objects, vb, inv_t)
        clr_buf = decodeColors(objects, vb)

        uv1_base = decodeUVs(objects, vb["texcoordArrays"][0]) if len(vb["texcoordArrays"]) > 0 else None
        uv2_base = decodeUVs(objects, vb["texcoordArrays"][1]) if len(vb["texcoordArrays"]) > 1 else None

        bone_idx_buf = None
        bone_wgt_buf = None
        max_weights = 0

        if node["type"] == OT_SKINNED_MESH and bones:
            vtx_weights = [[] for _ in range(vtx_count)]
            fallback_bone = node_to_bone.get(node["skeleton"], node_to_bone.get(n_idx, 0))
            for t_node, first_v, v_cnt, weight in node["transformReferences"]:
                if weight <= 0 or t_node not in node_to_bone:
                    continue
                b_id = node_to_bone[t_node]
                end_v = min(vtx_count, first_v + v_cnt)
                for vi in range(max(0, first_v), end_v):
                    vtx_weights[vi].append((b_id, float(weight)))

            max_weights = 4
            b_idx_bytes = bytearray(vtx_count * max_weights * 4)
            b_wgt_bytes = bytearray(vtx_count * max_weights * 4)

            for vi in range(vtx_count):
                pairs = vtx_weights[vi]
                if not pairs:
                    pairs = [(fallback_bone, 1.0)]
                else:
                    merged = {}
                    for b_id, w in pairs:
                        merged[b_id] = merged.get(b_id, 0.0) + w
                    pairs = sorted(merged.items(), key=lambda kv: -kv[1])[:max_weights]

                total_w = sum(w for _, w in pairs)
                if total_w <= 1e-8:
                    pairs = [(fallback_bone, 1.0)]
                    total_w = 1.0

                for slot in range(max_weights):
                    off = (vi * max_weights + slot) * 4
                    if slot < len(pairs):
                        struct.pack_into("<I", b_idx_bytes, off, pairs[slot][0])
                        struct.pack_into("<f", b_wgt_bytes, off, pairs[slot][1] / total_w)
                    else:
                        struct.pack_into("<I", b_idx_bytes, off, 0)
                        struct.pack_into("<f", b_wgt_bytes, off, 0.0)

            bone_idx_buf = bytes(b_idx_bytes)
            bone_wgt_buf = bytes(b_wgt_bytes)

        elif bones and n_idx in node_to_bone:
            max_weights = 1
            b_id = node_to_bone[n_idx]
            bone_idx_buf = struct.pack("<I", b_id) * vtx_count
            bone_wgt_buf = struct.pack("<f", 1.0) * vtx_count

        for sub_i, (ib_idx, app_idx) in enumerate(node["submeshes"]):
            ib = getObj(objects, ib_idx, (OT_TRIANGLE_STRIP_ARRAY,))
            if not ib:
                continue

            mat_name = default_mat_name
            cw_winding = False
            tex0_mat = None
            if app_idx in app_idx_to_mat_info:
                mat_name, cw_winding, tex0_mat = app_idx_to_mat_info[app_idx]
            elif mat_list:
                mat_name = mat_list[0].name

            tri_buf, tri_idx_cnt = decodeTriangleStripArray(ib, cw_winding)
            if tri_idx_cnt <= 0:
                continue

            rapi.rpgClearBufferBinds()
            mesh_name = "mesh_%03d_%d" % (n_idx, sub_i)
            rapi.rpgSetName(mesh_name)
            rapi.rpgSetMaterial(mat_name)

            rapi.rpgBindPositionBuffer(pos_buf, noesis.RPGEODATA_FLOAT, 12)
            if nrm_buf:
                rapi.rpgBindNormalBuffer(nrm_buf, noesis.RPGEODATA_FLOAT, 12)
            if clr_buf:
                rapi.rpgBindColorBuffer(clr_buf, noesis.RPGEODATA_FLOAT, 16, 4)

            if tex0_mat is not None and len(vb["texcoordArrays"]) > 0:
                uv1_buf = decodeUVs(objects, vb["texcoordArrays"][0], tex0_mat)
            else:
                uv1_buf = uv1_base
            if uv1_buf:
                rapi.rpgBindUV1Buffer(uv1_buf, noesis.RPGEODATA_FLOAT, 8)
            if uv2_base:
                rapi.rpgBindUV2Buffer(uv2_base, noesis.RPGEODATA_FLOAT, 8)

            if bone_idx_buf and bone_wgt_buf and max_weights > 0:
                rapi.rpgBindBoneIndexBuffer(bone_idx_buf, noesis.RPGEODATA_UINT, 4 * max_weights, max_weights)
                rapi.rpgBindBoneWeightBuffer(bone_wgt_buf, noesis.RPGEODATA_FLOAT, 4 * max_weights, max_weights)

            if node["type"] == OT_MORPHING_MESH and node["morphTargets"]:
                committed_frames = 0
                for mt_vb_idx, _ in node["morphTargets"]:
                    mt_vb = getObj(objects, mt_vb_idx, (OT_VERTEX_BUFFER,))
                    if not mt_vb:
                        continue
                    mt_pos, mt_vc = decodePositions(objects, mt_vb, w_mat)
                    if not mt_pos or mt_vc != vtx_count:
                        continue
                    rapi.rpgFeedMorphTargetPositions(mt_pos, noesis.RPGEODATA_FLOAT, 12)
                    mt_nrm = decodeNormals(objects, mt_vb, inv_t)
                    if mt_nrm:
                        rapi.rpgFeedMorphTargetNormals(mt_nrm, noesis.RPGEODATA_FLOAT, 12)
                    rapi.rpgCommitMorphFrame(mt_vc)
                    committed_frames += 1
                if committed_frames > 0:
                    rapi.rpgCommitMorphFrameSet()

            rapi.rpgCommitTriangles(tri_buf, noesis.RPGEODATA_UINT, tri_idx_cnt, noesis.RPGEO_TRIANGLE, 1)
            mesh_count += 1

    rapi.rpgClearBufferBinds()

    if mesh_count > 0:
        mdl = rapi.rpgConstructModel()
    elif tex_list:
        mdl = NoeModel([])
    else:
        return None

    mdl.setModelMaterials(NoeModelMaterials(tex_list, mat_list))
    if bones:
        mdl.setBones(bones)
    if anims:
        mdl.setAnims(anims)
    return mdl


def m3gLoadModel(data, mdlList):
    src_path = noesis.getSelectedFile()
    base_dir = os.path.dirname(src_path) if src_path else ""
    objects = parseM3GStream(data, base_dir)
    if len(objects) <= 1:
        return 0

    mdl = buildSceneAndAnimations(objects)
    if mdl is None:
        return 0

    mdlList.append(mdl)
    return 1