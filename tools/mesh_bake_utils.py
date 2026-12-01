#!/usr/bin/env python3
"""
Shared High-to-Low Poly Mesh Processing, UV Unwrapping, Texture Baking Helpers,
Bedrock `poly_mesh` Exporter (`MCPE-186053`-safe), and Binary FBX v7400 Writer.

Used by both Pack 02 (`export_splat_mesh.py`) and Pack 04 (`export_fbx_mesh.py`).
"""
import json
import math
import struct
import zlib
from pathlib import Path

import fast_simplification
import numba
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter, label, sobel
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# ==============================================================================
# 1. Connected-Component Cleaning, Safe Winding & High-to-Low Decimation
# ==============================================================================
def keep_largest_component_arrays(
    verts: np.ndarray,
    tris: np.ndarray,
    tri_uvs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Keep only the largest connected triangle component and strip any floating vertices."""
    edges_r = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    edges_c = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    adj = csr_matrix(
        (np.ones(len(edges_r), dtype=np.int8), (edges_r, edges_c)),
        shape=(len(verts), len(verts)),
    )
    n_comp, labels = connected_components(adj, directed=False)
    if n_comp > 1:
        counts = np.bincount(labels)
        main_lbl = int(np.argmax(counts))
        keep_f = labels[tris[:, 0]] == main_lbl
        tris = tris[keep_f]
        if tri_uvs is not None:
            tri_uvs = tri_uvs[keep_f]

    used, inv = np.unique(tris, return_inverse=True)
    if len(used) < len(verts) or n_comp > 1:
        verts = verts[used]
        tris = inv.reshape(-1, 3).astype(np.int32)
    return verts, tris, tri_uvs


def ensure_unit_vertex_normals(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return finite unit-length vertex normals, falling back to outward radial vectors."""
    if len(mesh.vertices) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    vn = np.asarray(mesh.vertex_normals, dtype=np.float32).copy()
    lens = np.linalg.norm(vn, axis=1)
    bad = (~np.isfinite(lens)) | (lens < 1e-6)
    if np.any(bad):
        rad = np.asarray(mesh.vertices[bad], dtype=np.float32) - np.asarray(mesh.centroid, dtype=np.float32)
        rlen = np.linalg.norm(rad, axis=1, keepdims=True)
        rad = np.where(rlen > 1e-6, rad / np.maximum(rlen, 1e-6), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
        vn[bad] = rad
        lens[bad] = 1.0
    vn /= np.maximum(lens[:, None], 1e-8)
    mesh.vertex_normals = vn
    return vn


def _orient_nonwatertight_manifold_sheets(mesh: trimesh.Trimesh) -> None:
    """
    Make face winding consistent within each valence-2 manifold sheet via BFS
    (without blindly traversing non-manifold edges), then ensure positive outward volume.
    """
    faces = mesh.faces.copy()
    n_faces = len(faces)
    if n_faces == 0:
        return

    areas = mesh.area_faces.astype(np.float64)
    edge_map: dict[tuple[int, int], list[tuple[int, bool]]] = {}
    for fid in range(n_faces):
        a, b, c = int(faces[fid, 0]), int(faces[fid, 1]), int(faces[fid, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append((fid, u < v))

    man_adj: list[list[tuple[int, bool]]] = [[] for _ in range(n_faces)]
    for entries in edge_map.values():
        if len(entries) == 2:
            (f0, fwd0), (f1, fwd1) = entries
            same_dir = fwd0 == fwd1
            man_adj[f0].append((f1, same_dir))
            man_adj[f1].append((f0, same_dir))

    visited = np.zeros(n_faces, dtype=bool)
    flip = np.zeros(n_faces, dtype=bool)
    for seed in np.argsort(-areas):
        s = int(seed)
        if visited[s]:
            continue
        visited[s] = True
        flip[s] = False
        comp = [s]
        head = 0
        while head < len(comp):
            cur = comp[head]
            head += 1
            cur_flip = flip[cur]
            for nb, same_dir in man_adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    flip[nb] = (not cur_flip) if same_dir else cur_flip
                    comp.append(nb)
        comp_arr = np.array(comp, dtype=np.int32)
        comp_flip = flip[comp_arr]
        if float(np.sum(areas[comp_arr[comp_flip]])) > float(np.sum(areas[comp_arr[~comp_flip]])):
            flip[comp_arr] = ~comp_flip

    if np.any(flip):
        faces[flip] = faces[flip][:, [0, 2, 1]]
        mesh.faces = faces

    vol = float(mesh.volume)
    if vol < 0.0:
        mesh.invert()
    elif abs(vol) < 1e-7:
        vn = ensure_unit_vertex_normals(mesh)
        rad = mesh.vertices - mesh.centroid
        if float(np.mean(np.sum(rad * vn, axis=1))) < 0.0:
            mesh.invert()


def _weld_micro_edges(
    verts: np.ndarray,
    faces: np.ndarray,
    tol_frac: float = 2e-4,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Collapse short micro-edges via union-find without welding non-adjacent surfaces."""
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return verts, faces, 0

    span = max(float((verts.max(axis=0) - verts.min(axis=0)).max()), 1e-6)
    tol = span * tol_frac
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    lens = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    short = edges[lens < tol]
    if len(short) == 0:
        return verts, faces, 0

    parent = np.arange(len(verts), dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    merged = 0
    for a, b in short:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
            merged += 1

    roots = np.array([_find(i) for i in range(len(verts))], dtype=np.int64)
    uniq, inv = np.unique(roots, return_inverse=True)
    new_v = np.zeros((len(uniq), 3), dtype=np.float64)
    cnt = np.zeros(len(uniq), dtype=np.float64)
    np.add.at(new_v, inv, verts)
    np.add.at(cnt, inv, 1.0)
    new_v /= cnt[:, None]

    new_f = inv[faces]
    valid = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 2] != new_f[:, 0])
    new_f = new_f[valid]
    if len(new_f) == 0:
        return new_v, new_f, merged

    # Cancel opposite-winding duplicate triples and deduplicate identical faces.
    skey = np.sort(new_f, axis=1)
    _, inv_k, counts_k = np.unique(skey, axis=0, return_inverse=True, return_counts=True)
    if np.any(counts_k > 1):
        keep_mask = np.ones(len(new_f), dtype=bool)
        for ki in np.where(counts_k > 1)[0]:
            idxs = np.where(inv_k == ki)[0]
            f0 = new_f[idxs[0]]
            pos_i = []
            neg_i = []
            for ix in idxs:
                fb = new_f[ix]
                same = any(
                    f0[0] == fb[s] and f0[1] == fb[(s + 1) % 3] and f0[2] == fb[(s + 2) % 3]
                    for s in range(3)
                )
                if same:
                    pos_i.append(ix)
                else:
                    neg_i.append(ix)
            n_cancel = min(len(pos_i), len(neg_i))
            for ix in pos_i[:n_cancel] + neg_i[:n_cancel]:
                keep_mask[ix] = False
            rem = pos_i[n_cancel:] + neg_i[n_cancel:]
            for ix in rem[1:]:
                keep_mask[ix] = False
        new_f = new_f[keep_mask]

    return new_v, new_f, merged


def decimate_and_clean_mesh(
    hi_verts: np.ndarray,
    hi_tris: np.ndarray,
    target_tris: int = 16000,
    smooth_iters: int = 1,
) -> trimesh.Trimesh:
    """
    Clean a high-poly mesh to its single main enclosed object, decimate via QEM,
    strip any post-decimation fragments/floating vertices, enforce consistent outward
    winding, and optionally apply flip-guarded Taubin smoothing.
    """
    v_clean, f_clean, _ = keep_largest_component_arrays(hi_verts, hi_tris)
    if len(f_clean) > target_tris:
        v_low, f_low = fast_simplification.simplify(
            v_clean, f_clean, target_count=int(target_tris), agg=5
        )
        if len(f_low) > int(target_tris * 1.15):
            v_low, f_low = fast_simplification.simplify(
                v_clean, f_clean, target_count=int(target_tris), agg=7
            )
    else:
        v_low, f_low = v_clean, f_clean

    mesh = trimesh.Trimesh(vertices=v_low, faces=f_low, process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()

    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda m: len(m.faces))
    mesh.remove_unreferenced_vertices()

    if len(mesh.faces) > 0:
        if mesh.is_watertight:
            if float(mesh.volume) < 0.0:
                mesh.invert()
            trimesh.repair.fix_normals(mesh)
        else:
            _orient_nonwatertight_manifold_sheets(mesh)

    if smooth_iters > 0 and len(mesh.faces) > 0:
        for _ in range(smooth_iters):
            pre_verts = mesh.vertices.copy()
            pre_fn = mesh.face_normals.copy()
            trimesh.smoothing.filter_taubin(mesh, lamb=0.30, nu=-0.32, iterations=1)
            post_fn = mesh.face_normals
            dots = np.sum(pre_fn * post_fn, axis=1)
            bad_faces = np.where((dots <= 0.1) | ~np.isfinite(dots))[0]
            if len(bad_faces) > 0:
                bad_verts = np.unique(mesh.faces[bad_faces])
                reverted = mesh.vertices.copy()
                reverted[bad_verts] = pre_verts[bad_verts]
                mesh.vertices = reverted

        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:
            mesh = max(parts, key=lambda m: len(m.faces))
        mesh.remove_unreferenced_vertices()
        if len(mesh.faces) > 0 and float(mesh.volume) < 0.0:
            mesh.invert()

    if len(mesh.faces) > 0:
        wv, wf, n_merged = _weld_micro_edges(mesh.vertices, mesh.faces, tol_frac=2e-4)
        if n_merged > 0 and len(wf) > 0:
            mesh = trimesh.Trimesh(vertices=wv, faces=wf, process=False)
            mesh.remove_unreferenced_vertices()
            parts = mesh.split(only_watertight=False)
            if len(parts) > 1:
                mesh = max(parts, key=lambda m: len(m.faces))
            mesh.remove_unreferenced_vertices()
            if len(mesh.faces) > 0:
                if mesh.is_watertight:
                    if float(mesh.volume) < 0.0:
                        mesh.invert()
                    trimesh.repair.fix_normals(mesh)
                else:
                    _orient_nonwatertight_manifold_sheets(mesh)

    ensure_unit_vertex_normals(mesh)
    return mesh


# ==============================================================================
# 2. Overlap-Free Positive-Handedness UV Unwrapping & Skyline OBB Packer
# ==============================================================================
def _ortho_basis_for_normal(n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal basis `(n, u_ax, v_ax)` with `cross(u_ax, v_ax) = +n`."""
    n = n / max(float(np.linalg.norm(n)), 1e-8)
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t = np.cross(ref, n)
    t /= max(float(np.linalg.norm(t)), 1e-8)
    b = np.cross(n, t)
    return n, t, b


def _split_disconnected_groups(
    fids: np.ndarray,
    nbr_list: list[list[int]],
) -> list[np.ndarray]:
    """Group `fids` into edge-connected face components so peeled regions stay cohesive."""
    if len(fids) <= 1:
        return [fids]
    allowed = set(int(f) for f in fids)
    visited: set[int] = set()
    groups: list[np.ndarray] = []
    for seed in fids:
        s = int(seed)
        if s in visited:
            continue
        comp = [s]
        visited.add(s)
        head = 0
        while head < len(comp):
            cur = comp[head]
            head += 1
            for nb in nbr_list[cur]:
                if nb in allowed and nb not in visited:
                    visited.add(nb)
                    comp.append(nb)
        groups.append(np.array(comp, dtype=np.int32))
    return groups


def _emit_single_face_charts(
    face_ids: np.ndarray,
    face_normals: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for fid in face_ids:
        _, tu, tv = _ortho_basis_for_normal(face_normals[fid])
        out.append((np.array([fid], dtype=np.int32), tu, tv))
    return out


def _split_chart_if_overlapping(
    face_ids: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    nbr_list: list[list[int]],
    depth_limit: int = 5,
    min_area2: float = 1e-10,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Ensure every face in a chart projects with positive 2D area and zero self-overlap.
    Returns a list of `(chart_face_ids, u_axis, v_axis)` where `cross(u_axis, v_axis) = +n_dir`.
    """
    if len(face_ids) <= 1:
        return _emit_single_face_charts(face_ids, face_normals)

    mean_n = np.mean(face_normals[face_ids], axis=0)
    n_len = float(np.linalg.norm(mean_n))
    if n_len < 1e-6:
        mean_n = face_normals[face_ids[0]]
    n_dir, u_ax, v_ax = _ortho_basis_for_normal(mean_n)

    dots = face_normals[face_ids] @ n_dir
    valid_mask = dots > 0.22
    if not np.all(valid_mask):
        if depth_limit <= 0:
            return _emit_single_face_charts(face_ids, face_normals)
        good = face_ids[valid_mask]
        bad = face_ids[~valid_mask]
        if len(good) == 0:
            seed_n = face_normals[face_ids[0]]
            valid_mask = (face_normals[face_ids] @ seed_n) > 0.22
            good = face_ids[valid_mask]
            bad = face_ids[~valid_mask]
        out = []
        if len(good) > 0:
            next_d = depth_limit if len(bad) > 0 else depth_limit - 1
            for g in _split_disconnected_groups(good, nbr_list):
                out.extend(_split_chart_if_overlapping(g, verts, faces, face_normals, nbr_list, next_d, min_area2=min_area2))
        if len(bad) > 0:
            for b in _split_disconnected_groups(bad, nbr_list):
                out.extend(_split_chart_if_overlapping(b, verts, faces, face_normals, nbr_list, depth_limit - 1, min_area2=min_area2))
        return out

    tri_v = verts[faces[face_ids]]
    uv2 = np.stack([tri_v @ u_ax, tri_v @ v_ax], axis=-1)
    e1 = uv2[:, 1] - uv2[:, 0]
    e2 = uv2[:, 2] - uv2[:, 0]
    areas2 = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    if np.any(areas2 <= min_area2):
        if depth_limit <= 0:
            return _emit_single_face_charts(face_ids, face_normals)
        pos_f = face_ids[areas2 > min_area2]
        neg_f = face_ids[areas2 <= min_area2]
        if len(pos_f) == 0:
            return _emit_single_face_charts(face_ids, face_normals)
        out = []
        for g in _split_disconnected_groups(pos_f, nbr_list):
            out.extend(_split_chart_if_overlapping(g, verts, faces, face_normals, nbr_list, depth_limit - 1, min_area2=min_area2))
        for b in _split_disconnected_groups(neg_f, nbr_list):
            out.extend(_split_chart_if_overlapping(b, verts, faces, face_normals, nbr_list, depth_limit - 1, min_area2=min_area2))
        return out

    mins = uv2.reshape(-1, 2).min(axis=0)
    maxs = uv2.reshape(-1, 2).max(axis=0)
    span = np.maximum(maxs - mins, 1e-6)
    cents_2d = uv2.mean(axis=1)
    gx = np.clip(((cents_2d[:, 0] - mins[0]) / span[0] * 48).astype(np.int32), 0, 47)
    gy = np.clip(((cents_2d[:, 1] - mins[1]) / span[1] * 48).astype(np.int32), 0, 47)
    cell_ids = gy * 48 + gx
    depths = tri_v.mean(axis=1) @ n_dir
    has_overlap = False
    order = np.argsort(cell_ids)
    sorted_cells = cell_ids[order]
    sorted_depths = depths[order]
    thresh = float(np.max(span)) * 0.15
    i = 0
    n_c = len(sorted_cells)
    while i < n_c:
        j = i + 1
        while j < n_c and sorted_cells[j] == sorted_cells[i]:
            j += 1
        if j - i >= 2:
            d_slice = sorted_depths[i:j]
            if float(d_slice.max() - d_slice.min()) > thresh:
                has_overlap = True
                break
        i = j

    if not has_overlap:
        return [(face_ids, u_ax, v_ax)]

    if depth_limit <= 0:
        return _emit_single_face_charts(face_ids, face_normals)

    med_d = float(np.median(depths))
    front = face_ids[depths >= med_d]
    back = face_ids[depths < med_d]
    if len(front) == 0 or len(back) == 0:
        half = len(face_ids) // 2
        front, back = face_ids[:half], face_ids[half:]
    out = []
    for g in _split_disconnected_groups(front, nbr_list):
        out.extend(_split_chart_if_overlapping(g, verts, faces, face_normals, nbr_list, depth_limit - 1, min_area2=min_area2))
    for g in _split_disconnected_groups(back, nbr_list):
        out.extend(_split_chart_if_overlapping(g, verts, faces, face_normals, nbr_list, depth_limit - 1, min_area2=min_area2))
    return out


def _merge_small_charts(
    charts: list[np.ndarray],
    face_normals: np.ndarray,
    areas: np.ndarray,
    nbr_list: list[list[int]],
    max_small_faces: int = 16,
    min_face_dot: float = 0.25,
) -> list[np.ndarray]:
    """Merge small adjacent UV charts into compatible neighboring charts (2 passes)."""
    face_to_chart = np.empty(len(face_normals), dtype=np.int32)
    chart_faces: dict[int, list[int]] = {}
    chart_mean_n: dict[int, np.ndarray] = {}

    for cid, f_arr in enumerate(charts):
        flist = [int(f) for f in f_arr]
        chart_faces[cid] = flist
        for f in flist:
            face_to_chart[f] = cid
        wn = np.sum(face_normals[f_arr] * areas[f_arr, None], axis=0)
        nl = float(np.linalg.norm(wn))
        chart_mean_n[cid] = (wn / nl) if nl > 1e-6 else face_normals[flist[0]].copy()

    for _ in range(2):
        small_ids = sorted(
            [cid for cid, flist in chart_faces.items() if 0 < len(flist) <= max_small_faces],
            key=lambda c: len(chart_faces[c]),
        )
        merged_any = False
        for cid in small_ids:
            flist = chart_faces.get(cid)
            if not flist or len(flist) > max_small_faces:
                continue
            nbr_charts: set[int] = set()
            for f in flist:
                for nb in nbr_list[f]:
                    ncid = int(face_to_chart[nb])
                    if ncid != cid and ncid in chart_faces:
                        nbr_charts.add(ncid)
            if not nbr_charts:
                continue

            f_arr = np.array(flist, dtype=np.int32)
            fn_sub = face_normals[f_arr]
            best_target = -1
            best_score = -1.0
            for ncid in nbr_charts:
                n_nbr = chart_mean_n[ncid]
                dots = fn_sub @ n_nbr
                min_d = float(dots.min())
                if min_d >= min_face_dot:
                    score = float(dots.mean()) + 0.05 * math.log1p(len(chart_faces[ncid]))
                    if score > best_score:
                        best_score = score
                        best_target = ncid

            if best_target >= 0:
                chart_faces[best_target].extend(flist)
                for f in flist:
                    face_to_chart[f] = best_target
                del chart_faces[cid]
                del chart_mean_n[cid]
                t_arr = np.array(chart_faces[best_target], dtype=np.int32)
                wn = np.sum(face_normals[t_arr] * areas[t_arr, None], axis=0)
                nl = float(np.linalg.norm(wn))
                if nl > 1e-6:
                    chart_mean_n[best_target] = wn / nl
                merged_any = True
        if not merged_any:
            break

    return [np.array(flist, dtype=np.int32) for flist in chart_faces.values() if flist]


def _skyline_pack_charts(
    chart_dims: list[tuple[int, int]],
    atlas_res: int,
    pad_px: int,
) -> list[tuple[int, int, int, int, bool]] | None:
    """
    Skyline bottom-left best-fit rectangle packer within `[pad_px, atlas_res - pad_px]`.
    Tests both `(pw, ph)` and 90-degree rotated `(ph, pw)` orientations per chart.
    Returns `[(x, y, placed_w, placed_h, rotated)]`.
    """
    max_coord = atlas_res - pad_px
    if max_coord <= pad_px:
        return None
    skyline: list[tuple[int, int, int]] = [(pad_px, max_coord, pad_px)]
    placements: list[tuple[int, int, int, int, bool]] = []

    for pw, ph in chart_dims:
        best_y = atlas_res + 1
        best_peak = atlas_res + 1
        best_x = atlas_res + 1
        best_rot = False
        best_w, best_h = pw, ph
        n_seg = len(skyline)

        for rot, (cw, ch) in ((False, (pw, ph)), (True, (ph, pw))):
            if cw + 2 * pad_px > atlas_res or ch + 2 * pad_px > atlas_res:
                continue
            for i in range(n_seg):
                cand_x = skyline[i][0]
                if cand_x + cw > max_coord:
                    break
                req_end = min(max_coord, cand_x + cw + pad_px)
                seg_max_y = skyline[i][2]
                cov_end = skyline[i][1]
                j = i + 1
                while cov_end < req_end and j < n_seg:
                    if skyline[j][2] > seg_max_y:
                        seg_max_y = skyline[j][2]
                    cov_end = skyline[j][1]
                    j += 1
                if cov_end < req_end or seg_max_y + ch > max_coord:
                    continue
                peak = seg_max_y + ch
                if (
                    seg_max_y < best_y
                    or (seg_max_y == best_y and peak < best_peak)
                    or (seg_max_y == best_y and peak == best_peak and cand_x < best_x)
                ):
                    best_y = seg_max_y
                    best_peak = peak
                    best_x = cand_x
                    best_rot = rot
                    best_w, best_h = cw, ch

        if best_y > max_coord:
            return None

        placements.append((best_x, best_y, best_w, best_h, best_rot))

        rx0 = best_x
        rx1 = min(max_coord, best_x + best_w + pad_px)
        new_h = min(max_coord, best_y + best_h + pad_px)
        updated: list[tuple[int, int, int]] = []
        inserted = False
        for sx0, sx1, sy in skyline:
            if sx1 <= rx0 or sx0 >= rx1:
                if not inserted and sx0 >= rx1:
                    updated.append((rx0, rx1, new_h))
                    inserted = True
                updated.append((sx0, sx1, sy))
            else:
                if sx0 < rx0:
                    updated.append((sx0, rx0, sy))
                if not inserted:
                    updated.append((rx0, rx1, new_h))
                    inserted = True
                if sx1 > rx1:
                    updated.append((rx1, sx1, sy))
        if not inserted:
            updated.append((rx0, rx1, new_h))

        merged: list[tuple[int, int, int]] = []
        for seg in updated:
            if seg[0] >= seg[1]:
                continue
            if merged and merged[-1][2] == seg[2] and merged[-1][1] == seg[0]:
                prev = merged[-1]
                merged[-1] = (prev[0], seg[1], prev[2])
            else:
                merged.append(seg)
        skyline = merged

    return placements


def unwrap_connected_charts(
    mesh: trimesh.Trimesh,
    atlas_res: int = 2048,
    pad_px: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build overlap-free connected planar UV charts via area-weighted normal-cone growing,
    small-chart merging, minimum-area OBB alignment, positive UV winding, and skyline packing.
    Returns `(uv_coords [N_uv, 2], face_uv_idx [N_f, 3])` with bottom-up `[0, 1]` UVs.
    """
    if pad_px is None:
        pad_px = max(1, atlas_res // 32) if atlas_res < 256 else max(4, min(8, atlas_res // 256))

    verts = mesh.vertices.astype(np.float32)
    faces = mesh.faces.astype(np.int32)
    fn = mesh.face_normals.astype(np.float32)
    n_faces = len(faces)

    nbr_list: list[list[int]] = [[] for _ in range(n_faces)]
    for f0, f1 in mesh.face_adjacency:
        a, b = int(f0), int(f1)
        nbr_list[a].append(b)
        nbr_list[b].append(a)

    areas = mesh.area_faces.astype(np.float32)
    seed_order = np.argsort(-areas)
    assigned = np.zeros(n_faces, dtype=bool)
    min_dot = 0.42

    grouped_charts: list[np.ndarray] = []
    for seed in seed_order:
        s = int(seed)
        if assigned[s]:
            continue
        assigned[s] = True
        chart = [s]
        w_vec = fn[s] * max(float(areas[s]), 1e-8)
        nl = float(np.linalg.norm(w_vec))
        mean_n = (w_vec / nl) if nl > 1e-6 else fn[s].copy()
        head = 0
        while head < len(chart):
            cur = chart[head]
            head += 1
            for nb in nbr_list[cur]:
                if assigned[nb]:
                    continue
                if float(np.dot(fn[nb], mean_n)) >= min_dot:
                    assigned[nb] = True
                    chart.append(nb)
                    w_vec = w_vec + fn[nb] * max(float(areas[nb]), 1e-8)
                    nl = float(np.linalg.norm(w_vec))
                    if nl > 1e-6:
                        mean_n = w_vec / nl
        grouped_charts.append(np.array(chart, dtype=np.int32))

    grouped_charts = _merge_small_charts(grouped_charts, fn, areas, nbr_list)

    mesh_span = max(float((verts.max(axis=0) - verts.min(axis=0)).max()), 1e-6)
    min_area2 = max(1e-12, 1e-9 * (mesh_span ** 2))
    raw_charts = []
    for f_arr in grouped_charts:
        raw_charts.extend(_split_chart_if_overlapping(f_arr, verts, faces, fn, nbr_list, min_area2=min_area2))

    # Precompute 18 OBB rotation angles in [0, pi/2) with det=+1
    angles = [k * (math.pi * 0.5) / 18.0 for k in range(18)]
    cos_sin = [(math.cos(a), math.sin(a)) for a in angles]

    chart_data = []
    total_area_2d = 0.0
    for f_arr, u_ax, v_ax in raw_charts:
        used_v, inv_f = np.unique(faces[f_arr], return_inverse=True)
        pts = verts[used_v]
        u_raw = pts @ u_ax
        v_raw = pts @ v_ax

        best_obb_area = 1e30
        best_ur, best_vr = u_raw, v_raw
        best_w, best_h = 1.0, 1.0
        for ca, sa in cos_sin:
            ur = u_raw * ca - v_raw * sa
            vr = u_raw * sa + v_raw * ca
            w_cand = max(float(ur.max() - ur.min()), 1e-4)
            h_cand = max(float(vr.max() - vr.min()), 1e-4)
            area_cand = w_cand * h_cand
            if area_cand < best_obb_area:
                best_obb_area = area_cand
                best_ur, best_vr = ur, vr
                best_w, best_h = w_cand, h_cand

        # Orient horizontally (w >= h) via +90 deg det=+1 rotation so handedness stays positive
        if best_h > best_w:
            best_ur, best_vr = -best_vr, best_ur
            best_w, best_h = best_h, best_w

        u_min = float(best_ur.min())
        v_max = float(best_vr.max())
        total_area_2d += best_w * best_h
        chart_data.append({
            "f_arr": f_arr,
            "inv_f": inv_f.reshape(-1, 3),
            "u_local": (best_ur - u_min).astype(np.float32),
            # Flip local image-Y relative to v_max so bottom-up (1.0 - v_px/res) preserves +det
            "v_local": (v_max - best_vr).astype(np.float32),
            "w": best_w,
            "h": best_h,
        })

    chart_data.sort(key=lambda c: (max(c["w"], c["h"]), c["w"] * c["h"]), reverse=True)

    lo_scale = 0.05
    hi_scale = (atlas_res * 0.98) / math.sqrt(max(total_area_2d, 1e-6)) * 1.8

    def _pack_at_scale(scale: float):
        dims = [
            (max(2, int(math.ceil(ch["w"] * scale))), max(2, int(math.ceil(ch["h"] * scale))))
            for ch in chart_data
        ]
        return _skyline_pack_charts(dims, atlas_res, pad_px)

    best_scale = lo_scale
    best_placements = None
    for _ in range(28):
        mid = 0.5 * (lo_scale + hi_scale)
        res = _pack_at_scale(mid)
        if res is not None:
            best_scale = mid
            best_placements = res
            lo_scale = mid
        else:
            hi_scale = mid

    if best_placements is None:
        best_placements = _pack_at_scale(lo_scale)
        if best_placements is None:
            raise RuntimeError("Failed to pack UV charts into atlas")

    uv_list = []
    face_uv_idx = np.zeros((n_faces, 3), dtype=np.int32)
    uv_offset = 0
    for ch, (px0, py0, _, _, rot) in zip(chart_data, best_placements):
        if rot:
            u_local = ch["h"] - ch["v_local"]
            v_local = ch["u_local"]
        else:
            u_local = ch["u_local"]
            v_local = ch["v_local"]
        u_px = px0 + u_local * best_scale
        v_px = py0 + v_local * best_scale
        u_norm = u_px / float(atlas_res)
        v_norm = 1.0 - (v_px / float(atlas_res))
        uv_list.append(np.column_stack([u_norm, v_norm]))
        face_uv_idx[ch["f_arr"]] = ch["inv_f"] + uv_offset
        uv_offset += len(u_norm)

    uv_coords = np.vstack(uv_list).astype(np.float32)

    # Guard against 6-decimal quantized degeneracy or sign flip on razor-thin slivers.
    ru = np.round(uv_coords.astype(np.float64), 6)
    u0, u1, u2 = ru[face_uv_idx[:, 0]], ru[face_uv_idx[:, 1]], ru[face_uv_idx[:, 2]]
    det = (u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (u1[:, 1] - u0[:, 1]) * (u2[:, 0] - u0[:, 0])
    bad_f = np.where(det <= 1e-12)[0]
    if len(bad_f) > 0:
        eps = 2e-5
        extra_uvs = []
        base_idx = len(uv_coords)
        for fi in bad_f:
            tri_uv = uv_coords[face_uv_idx[fi]]
            cu = float(np.clip(tri_uv[:, 0].mean(), 1e-4, 1.0 - 1e-4))
            cv = float(np.clip(tri_uv[:, 1].mean(), 1e-4, 1.0 - 1e-4))
            extra_uvs.extend([[cu, cv], [cu + eps, cv], [cu, cv + eps]])
            face_uv_idx[fi] = [base_idx, base_idx + 1, base_idx + 2]
            base_idx += 3
        uv_coords = np.vstack([uv_coords, np.asarray(extra_uvs, dtype=np.float32)])

    return uv_coords, face_uv_idx


# ==============================================================================
# 3. UV Chart Texel Rasterizer, Hole Inpainting, Sharpening & PBR Helpers
# ==============================================================================
@numba.njit(fastmath=True, nogil=True)
def rasterize_low_uv_chart(
    atlas_res: int,
    low_verts: np.ndarray,
    low_norms: np.ndarray,
    low_faces: np.ndarray,
    low_uvs: np.ndarray,
    low_face_uvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Rasterize low-poly triangles in UV space and return covered texel attributes.
    Strictly-inside hits (`level=2`) overwrite margin hits (`level=1`) in-place, and
    bitangents preserve UV-space tangent handedness (`h * cross(N, T)`).
    """
    n_faces = len(low_faces)
    max_texels = atlas_res * atlas_res
    out_py = np.empty(max_texels, dtype=np.int32)
    out_px = np.empty(max_texels, dtype=np.int32)
    out_pos = np.empty((max_texels, 3), dtype=np.float32)
    out_norm = np.empty((max_texels, 3), dtype=np.float32)
    out_tan = np.empty((max_texels, 3), dtype=np.float32)
    out_bitan = np.empty((max_texels, 3), dtype=np.float32)
    visited = np.zeros((atlas_res, atlas_res), dtype=np.uint8)
    slot_map = np.full((atlas_res, atlas_res), -1, dtype=np.int32)
    count = 0

    for f_i in range(n_faces):
        i0, i1, i2 = low_faces[f_i, 0], low_faces[f_i, 1], low_faces[f_i, 2]
        u0_i, u1_i, u2_i = low_face_uvs[f_i, 0], low_face_uvs[f_i, 1], low_face_uvs[f_i, 2]

        p0 = low_verts[i0]
        p1 = low_verts[i1]
        p2 = low_verts[i2]
        n0 = low_norms[i0]
        n1 = low_norms[i1]
        n2 = low_norms[i2]

        ax = low_uvs[u0_i, 0] * atlas_res
        ay = (1.0 - low_uvs[u0_i, 1]) * atlas_res
        bx = low_uvs[u1_i, 0] * atlas_res
        by = (1.0 - low_uvs[u1_i, 1]) * atlas_res
        cx = low_uvs[u2_i, 0] * atlas_res
        cy = (1.0 - low_uvs[u2_i, 1]) * atlas_res

        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-8:
            continue
        inv_denom = 1.0 / denom

        du1 = low_uvs[u1_i, 0] - low_uvs[u0_i, 0]
        dv1 = low_uvs[u1_i, 1] - low_uvs[u0_i, 1]
        du2 = low_uvs[u2_i, 0] - low_uvs[u0_i, 0]
        dv2 = low_uvs[u2_i, 1] - low_uvs[u0_i, 1]
        uv_det = du1 * dv2 - du2 * dv1
        if abs(uv_det) > 1e-10:
            inv_uv = 1.0 / uv_det
            tx = ((p1[0] - p0[0]) * dv2 - (p2[0] - p0[0]) * dv1) * inv_uv
            ty = ((p1[1] - p0[1]) * dv2 - (p2[1] - p0[1]) * dv1) * inv_uv
            tz = ((p1[2] - p0[2]) * dv2 - (p2[2] - p0[2]) * dv1) * inv_uv
            tlen = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-8
            tx /= tlen
            ty /= tlen
            tz /= tlen

            bx_r = ((p2[0] - p0[0]) * du1 - (p1[0] - p0[0]) * du2) * inv_uv
            by_r = ((p2[1] - p0[1]) * du1 - (p1[1] - p0[1]) * du2) * inv_uv
            bz_r = ((p2[2] - p0[2]) * du1 - (p1[2] - p0[2]) * du2) * inv_uv
        else:
            tx, ty, tz = 1.0, 0.0, 0.0
            bx_r, by_r, bz_r = 0.0, 1.0, 0.0

        min_x = max(0, int(math.floor(min(ax, min(bx, cx)) - 1.0)))
        max_x = min(atlas_res - 1, int(math.ceil(max(ax, max(bx, cx)) + 1.0)))
        min_y = max(0, int(math.floor(min(ay, min(by, cy)) - 1.0)))
        max_y = min(atlas_res - 1, int(math.ceil(max(ay, max(by, cy)) + 1.0)))

        for py in range(min_y, max_y + 1):
            py_c = py + 0.5
            for px in range(min_x, max_x + 1):
                px_c = px + 0.5
                w0 = ((by - cy) * (px_c - cx) + (cx - bx) * (py_c - cy)) * inv_denom
                w1 = ((cy - ay) * (px_c - cx) + (ax - cx) * (py_c - cy)) * inv_denom
                w2 = 1.0 - w0 - w1
                if w0 < -0.02 or w1 < -0.02 or w2 < -0.02:
                    continue

                level = 2 if (w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0) else 1
                prev_level = visited[py, px]
                if prev_level >= level:
                    continue

                if prev_level == 0:
                    slot = count
                    slot_map[py, px] = slot
                    count += 1
                else:
                    slot = slot_map[py, px]
                visited[py, px] = level

                cw0 = max(0.0, w0)
                cw1 = max(0.0, w1)
                cw2 = max(0.0, w2)
                csum = cw0 + cw1 + cw2
                cw0 /= csum
                cw1 /= csum
                cw2 /= csum

                out_py[slot] = py
                out_px[slot] = px
                out_pos[slot, 0] = cw0 * p0[0] + cw1 * p1[0] + cw2 * p2[0]
                out_pos[slot, 1] = cw0 * p0[1] + cw1 * p1[1] + cw2 * p2[1]
                out_pos[slot, 2] = cw0 * p0[2] + cw1 * p1[2] + cw2 * p2[2]

                nx = cw0 * n0[0] + cw1 * n1[0] + cw2 * n2[0]
                ny = cw0 * n0[1] + cw1 * n1[1] + cw2 * n2[1]
                nz = cw0 * n0[2] + cw1 * n1[2] + cw2 * n2[2]
                nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
                nx /= nl
                ny /= nl
                nz /= nl
                out_norm[slot, 0] = nx
                out_norm[slot, 1] = ny
                out_norm[slot, 2] = nz

                ndott = nx * tx + ny * ty + nz * tz
                otx = tx - ndott * nx
                oty = ty - ndott * ny
                otz = tz - ndott * nz
                otl = math.sqrt(otx * otx + oty * oty + otz * otz)
                if otl < 1e-6:
                    if abs(ny) < 0.9:
                        otx, oty, otz = nz, 0.0, -nx
                    else:
                        otx, oty, otz = 0.0, -nz, ny
                    otl = math.sqrt(otx * otx + oty * oty + otz * otz) + 1e-8
                otx /= otl
                oty /= otl
                otz /= otl
                out_tan[slot, 0] = otx
                out_tan[slot, 1] = oty
                out_tan[slot, 2] = otz

                nt_x = ny * otz - nz * oty
                nt_y = nz * otx - nx * otz
                nt_z = nx * oty - ny * otx
                handed = 1.0 if (nt_x * bx_r + nt_y * by_r + nt_z * bz_r) >= 0.0 else -1.0
                out_bitan[slot, 0] = handed * nt_x
                out_bitan[slot, 1] = handed * nt_y
                out_bitan[slot, 2] = handed * nt_z

    return (
        out_py[:count],
        out_px[:count],
        out_pos[:count],
        out_norm[:count],
        out_tan[:count],
        out_bitan[:count],
    )


def inpaint_black_holes_3d(
    diff_rgb: np.ndarray,
    pys: np.ndarray,
    pxs: np.ndarray,
    t_pos: np.ndarray,
    t_norm: np.ndarray,
    min_hole_px: int = 12,
    atlas_res: int | None = None,
) -> tuple[np.ndarray, int]:
    """
    Detect unbaked exact-black `(0..1)` regions inside covered UV charts and inpaint
    them smoothly using 3D position + normal-aligned nearest valid texels.
    Returns `(repaired_rgb, n_holes_repaired)`.
    """
    if len(diff_rgb) == 0:
        return diff_rgb, 0

    H = atlas_res if atlas_res is not None else int(pys.max()) + 1
    W = H
    cov_mask = np.zeros((H, W), dtype=bool)
    cov_mask[pys, pxs] = True

    is_exact_black = (diff_rgb[:, 0] <= 1) & (diff_rgb[:, 1] <= 1) & (diff_rgb[:, 2] <= 1)
    if not np.any(is_exact_black):
        return diff_rgb, 0

    blk_grid = np.zeros((H, W), dtype=bool)
    blk_grid[pys[is_exact_black], pxs[is_exact_black]] = True

    lbl_arr, n_lbl = label(blk_grid, structure=np.ones((3, 3), dtype=np.int8))
    hole_grid = np.zeros((H, W), dtype=bool)
    if n_lbl > 0:
        counts = np.bincount(lbl_arr.ravel())
        large_lbls = np.flatnonzero(counts >= min_hole_px)
        large_lbls = large_lbls[large_lbls > 0]
        if len(large_lbls) > 0:
            hole_grid = np.isin(lbl_arr, large_lbls)
            fringe = binary_dilation(hole_grid, structure=np.ones((3, 3), dtype=bool)) & cov_mask & ~hole_grid
            luma_grid = np.full((H, W), 255, dtype=np.uint8)
            luma_grid[pys, pxs] = np.max(diff_rgb, axis=1)
            hole_grid |= fringe & (luma_grid < 18)

    # Also catch isolated exact-black specks surrounded by bright valid pixels
    val_grid = cov_mask & ~blk_grid
    sum_luma = np.zeros((H, W), dtype=np.float32)
    cnt_grid = np.zeros((H, W), dtype=np.float32)
    luma_f = np.zeros((H, W), dtype=np.float32)
    luma_f[pys, pxs] = np.max(diff_rgb, axis=1).astype(np.float32)
    val_f = val_grid.astype(np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sy0 = max(0, -dy)
            sy1 = H - max(0, dy)
            sx0 = max(0, -dx)
            sx1 = W - max(0, dx)
            ty0 = max(0, dy)
            ty1 = H - max(0, -dy)
            tx0 = max(0, dx)
            tx1 = W - max(0, -dx)
            sum_luma[ty0:ty1, tx0:tx1] += luma_f[sy0:sy1, sx0:sx1]
            cnt_grid[ty0:ty1, tx0:tx1] += val_f[sy0:sy1, sx0:sx1]
    mean_nbr = sum_luma / np.maximum(cnt_grid, 1.0)
    hole_grid |= blk_grid & (cnt_grid >= 1.0) & (mean_nbr > 25.0)

    hole_mask = hole_grid[pys, pxs]
    n_holes = int(np.sum(hole_mask))
    if n_holes == 0:
        return diff_rgb, 0

    valid_mask = ~hole_mask
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return diff_rgb, 0

    k = min(16, n_valid)
    tree = cKDTree(t_pos[valid_mask], leafsize=32)
    dists, nn = tree.query(t_pos[hole_mask], k=k, workers=-1)
    if k == 1:
        dists = dists[:, None]
        nn = nn[:, None]

    valid_indices = np.flatnonzero(valid_mask)[nn]
    n_q = t_norm[hole_mask][:, None, :]
    n_k = t_norm[valid_indices]
    ndot = np.maximum(0.15, np.sum(n_q * n_k, axis=-1))
    span = max(float(np.ptp(t_pos, axis=0).max()), 1e-3)
    eps = (1e-3 * span) ** 2
    weights = (ndot * ndot) / (dists * dists + eps)
    weights /= np.sum(weights, axis=1, keepdims=True)

    cols = diff_rgb[valid_indices].astype(np.float32)
    repaired = np.sum(cols * weights[..., None], axis=1)
    out = diff_rgb.copy()
    out[hole_mask] = np.clip(repaired + 0.5, 0.0, 255.0).astype(np.uint8)
    return out, n_holes


def sharpen_masked_atlas(
    atlas_rgba: np.ndarray,
    mask: np.ndarray,
    amount: float = 0.30,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply normalized masked Gaussian unsharp sharpening strictly inside `mask`."""
    if amount <= 0.0 or not np.any(mask):
        return atlas_rgba
    out = atlas_rgba.copy()
    m_f = mask.astype(np.float32)
    denom = np.maximum(gaussian_filter(m_f, sigma=sigma), 1e-6)
    for c in range(3):
        ch_f = atlas_rgba[..., c].astype(np.float32) * m_f
        blur = gaussian_filter(ch_f, sigma=sigma) / denom
        sharp = ch_f + amount * (ch_f - blur)
        out[..., c] = np.where(mask, np.clip(sharp + 0.5, 0.0, 255.0).astype(np.uint8), atlas_rgba[..., c])
    return out


def dilate_atlas(arr: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Fill uncovered gutter pixels via Euclidean nearest-neighbor dilation and set alpha=255."""
    if np.any(mask) and not np.all(mask):
        _, nearest_idx = distance_transform_edt(~mask, return_indices=True)
        for c in range(3):
            arr[..., c] = arr[nearest_idx[0], nearest_idx[1], c]
    arr[..., 3] = 255
    return Image.fromarray(arr, "RGBA")


def blend_micro_normals_from_diffuse(
    nrm_atlas: np.ndarray | None,
    diff_img: Image.Image,
    mask: np.ndarray,
    strength: float = 0.18,
    directx_y: bool = True,
) -> Image.Image:
    """
    Derive gentle tangent-space micro-normals from diffuse luminance gradients strictly
    inside eroded UV chart interiors, blend onto `nrm_atlas` (or flat normal), and dilate.
    Emits DirectX Y- green channel when `directx_y=True`. Returns an `"RGB"` Image.
    """
    H, W = mask.shape
    rgb = np.asarray(diff_img.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    sx = sobel(lum, axis=1) / 4.0
    sy = sobel(lum, axis=0) / 4.0
    interior = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    sx = np.where(interior, sx, 0.0)
    sy = np.where(interior, sy, 0.0)

    scale = strength * 2.0
    m_nx = np.clip(-sx * scale, -0.55, 0.55)
    # DirectX Y- points down in PNG rows (top edge of bright bump has sy>0 -> negative G offset)
    m_ny = np.clip((-sy if directx_y else sy) * scale, -0.55, 0.55)

    if nrm_atlas is None:
        nx = m_nx
        ny = m_ny
        nz = np.sqrt(np.maximum(0.01, 1.0 - nx * nx - ny * ny))
    else:
        nrm_f = nrm_atlas[..., :3].astype(np.float32) / 255.0 * 2.0 - 1.0
        bx, by, bz = nrm_f[..., 0], nrm_f[..., 1], np.maximum(0.05, nrm_f[..., 2])
        bl = np.sqrt(bx * bx + by * by + bz * bz) + 1e-8
        bx /= bl
        by /= bl
        bz /= bl
        nx = bx + m_nx
        ny = by + m_ny
        nz = bz
        nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
        nx /= nl
        ny /= nl
        nz /= nl

    out_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    out_rgba[..., 0] = np.clip((nx * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_rgba[..., 1] = np.clip((ny * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_rgba[..., 2] = np.clip((np.maximum(0.0, nz) * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return dilate_atlas(out_rgba, mask).convert("RGB")


def infer_gem_pbr_profile(name_hint: str) -> dict:
    """Return mineral-specific Bedrock MER parameters inferred from a gem filename/label."""
    key = name_hint.lower()
    if "gold" in key:
        return {"metal": 235, "rough_min": 44, "rough_max": 108, "metallic_mode": True}
    if "sphalerite" in key or "iron" in key:
        return {"metal": 95, "rough_min": 52, "rough_max": 135, "metallic_mode": True}
    if any(k in key for k in ("quartz", "calcite", "florite", "fluorite", "weloganite", "geode", "crystal")):
        return {"metal": 0, "rough_min": 36, "rough_max": 130, "metallic_mode": False}
    if any(k in key for k in ("malachite", "turquoise", "turqouise", "rhodochrosite", "red")):
        return {"metal": 0, "rough_min": 48, "rough_max": 145, "metallic_mode": False}
    return {"metal": 0, "rough_min": 46, "rough_max": 135, "metallic_mode": False}


def build_gem_mer_map(diff_img: Image.Image, mask: np.ndarray, name_hint: str) -> Image.Image:
    """
    Build a Bedrock PBR `metalness_emissive_roughness` (MER) RGB texture:
    - R: Metalness (modulated in dark crevices for metallic minerals)
    - G: Emissive (0 for natural minerals)
    - B: Roughness (smoother on bright facets, rougher in dark matrix/crevices)
    """
    prof = infer_gem_pbr_profile(name_hint)
    H, W = mask.shape
    rgb = np.asarray(diff_img.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    cmax = np.max(rgb, axis=-1)
    cmin = np.min(rgb, axis=-1)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

    if np.any(mask):
        lo, hi = np.percentile(lum[mask], [10, 95])
    else:
        lo, hi = 0.1, 0.9
    lum_n = np.clip((lum - float(lo)) / max(float(hi - lo), 0.08), 0.0, 1.0)
    gloss = np.clip(0.75 * lum_n + 0.25 * sat, 0.0, 1.0)

    r_min = float(prof["rough_min"])
    r_max = float(prof["rough_max"])
    rough = r_max - gloss * (r_max - r_min)

    if prof["metallic_mode"]:
        metal = float(prof["metal"]) * (0.55 + 0.45 * lum_n)
    else:
        metal = np.full((H, W), float(prof["metal"]), dtype=np.float32)

    m_f = mask.astype(np.float32)
    denom = np.maximum(gaussian_filter(m_f, sigma=1.0), 1e-6)
    rough = gaussian_filter(rough * m_f, sigma=1.0) / denom
    metal = gaussian_filter(metal * m_f, sigma=1.0) / denom

    mer_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    mer_rgba[..., 0] = np.clip(metal + 0.5, 0.0, 255.0).astype(np.uint8)
    mer_rgba[..., 1] = 0
    mer_rgba[..., 2] = np.clip(rough + 0.5, 0.0, 255.0).astype(np.uint8)
    return dilate_atlas(mer_rgba, mask).convert("RGB")


def write_texture_set_json(
    path: Path,
    color_name: str,
    normal_name: str | None = None,
    mer_name: str | None = None,
) -> None:
    """Write a Bedrock `minecraft:texture_set` JSON linking color, normal, and MER maps."""
    ts: dict[str, object] = {"color": color_name}
    if normal_name:
        ts["normal"] = normal_name
    if mer_name:
        ts["metalness_emissive_roughness"] = mer_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"format_version": "1.16.100", "minecraft:texture_set": ts}, indent=2) + "\n",
        encoding="utf-8",
    )


def save_rgb_png(img: Image.Image, path: Path) -> None:
    """Save a 3-channel RGB PNG (used for normal and MER PBR maps)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, optimize=True)


# ==============================================================================
# 4. Studio-Lit Supersampled 3/4 Item Icon Renderer
# ==============================================================================
@numba.njit(fastmath=True, nogil=True)
def _rasterize_mesh_icon(
    res: int,
    verts: np.ndarray,
    faces: np.ndarray,
    norms: np.ndarray,
    uvs: np.ndarray,
    face_uvs: np.ndarray,
    tex_rgb: np.ndarray,
) -> np.ndarray:
    """Orthographic Z-buffered 3/4 thumbnail rasterizer with bilinear sampling & studio lighting."""
    rgba = np.zeros((res, res, 4), dtype=np.uint8)
    zbuf = np.full((res, res), -1e30, dtype=np.float32)
    th, tw = tex_rgb.shape[0], tex_rgb.shape[1]

    yr, pr = math.radians(-25.0), math.radians(20.0)
    cx, cy, cz = math.sin(yr) * math.cos(pr), math.sin(pr), math.cos(yr) * math.cos(pr)
    rx, ry, rz = math.cos(yr), 0.0, -math.sin(yr)
    ux, uy, uz = -math.sin(yr) * math.sin(pr), math.cos(pr), -math.cos(yr) * math.sin(pr)

    # Key light slightly upper-left-front of camera
    lx, ly, lz = -0.45, 0.78, 0.43
    ll = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= ll
    ly /= ll
    lz /= ll

    u_proj = verts[:, 0] * rx + verts[:, 1] * ry + verts[:, 2] * rz
    v_proj = -(verts[:, 0] * ux + verts[:, 1] * uy + verts[:, 2] * uz)
    d_proj = verts[:, 0] * cx + verts[:, 1] * cy + verts[:, 2] * cz
    span = max(float(u_proj.max() - u_proj.min()), float(v_proj.max() - v_proj.min()), 1e-4)
    uc = 0.5 * float(u_proj.max() + u_proj.min())
    vc = 0.5 * float(v_proj.max() + v_proj.min())
    scale = (res * 0.84) / span

    sx = (u_proj - uc) * scale + res * 0.5
    sy = (v_proj - vc) * scale + res * 0.5

    for f_i in range(len(faces)):
        i0, i1, i2 = faces[f_i, 0], faces[f_i, 1], faces[f_i, 2]
        ax, ay, az = sx[i0], sy[i0], d_proj[i0]
        bx, by, bz = sx[i1], sy[i1], d_proj[i1]
        cx_p, cy_p, cz_p = sx[i2], sy[i2], d_proj[i2]

        denom = (by - cy_p) * (ax - cx_p) + (cx_p - bx) * (ay - cy_p)
        if abs(denom) < 1e-6:
            continue
        inv_d = 1.0 / denom

        n0 = norms[i0]
        n1 = norms[i1]
        n2 = norms[i2]
        u0_i, u1_i, u2_i = face_uvs[f_i, 0], face_uvs[f_i, 1], face_uvs[f_i, 2]
        x0 = max(0, int(math.floor(min(ax, min(bx, cx_p)))))
        x1 = min(res - 1, int(math.ceil(max(ax, max(bx, cx_p)))))
        y0 = max(0, int(math.floor(min(ay, min(by, cy_p)))))
        y1 = min(res - 1, int(math.ceil(max(ay, max(by, cy_p)))))

        for py in range(y0, y1 + 1):
            for px in range(x0, x1 + 1):
                w0 = ((by - cy_p) * (px + 0.5 - cx_p) + (cx_p - bx) * (py + 0.5 - cy_p)) * inv_d
                w1 = ((cy_p - ay) * (px + 0.5 - cx_p) + (ax - cx_p) * (py + 0.5 - cy_p)) * inv_d
                w2 = 1.0 - w0 - w1
                if w0 < 0.0 or w1 < 0.0 or w2 < 0.0:
                    continue
                depth = w0 * az + w1 * bz + w2 * cz_p
                if depth <= zbuf[py, px]:
                    continue
                zbuf[py, px] = depth

                u = w0 * uvs[u0_i, 0] + w1 * uvs[u1_i, 0] + w2 * uvs[u2_i, 0]
                v = w0 * uvs[u0_i, 1] + w1 * uvs[u1_i, 1] + w2 * uvs[u2_i, 1]
                fu = min(float(tw - 1), max(0.0, u * (tw - 1)))
                fv = min(float(th - 1), max(0.0, (1.0 - v) * (th - 1)))
                tx0 = int(math.floor(fu))
                ty0 = int(math.floor(fv))
                tx1 = min(tw - 1, tx0 + 1)
                ty1 = min(th - 1, ty0 + 1)
                dx = fu - tx0
                dy = fv - ty0

                nx = w0 * n0[0] + w1 * n1[0] + w2 * n2[0]
                ny = w0 * n0[1] + w1 * n1[1] + w2 * n2[1]
                nz = w0 * n0[2] + w1 * n1[2] + w2 * n2[2]
                nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
                nx /= nl
                ny /= nl
                nz /= nl

                ndotl = max(0.0, nx * lx + ny * ly + nz * lz)
                ndotv = min(1.0, abs(nx * cx + ny * cy + nz * cz))
                rim = (1.0 - ndotv) * (1.0 - ndotv)
                shade = min(1.12, max(0.80, 0.84 + 0.18 * ndotl + 0.06 * rim))

                for ch in range(3):
                    c00 = float(tex_rgb[ty0, tx0, ch])
                    c10 = float(tex_rgb[ty0, tx1, ch])
                    c01 = float(tex_rgb[ty1, tx0, ch])
                    c11 = float(tex_rgb[ty1, tx1, ch])
                    val = ((c00 * (1.0 - dx) + c10 * dx) * (1.0 - dy) + (c01 * (1.0 - dx) + c11 * dx) * dy) * shade
                    rgba[py, px, ch] = min(255, max(0, int(val + 0.5)))
                rgba[py, px, 3] = 255
    return rgba


def render_mesh_icon(
    mesh: trimesh.Trimesh,
    uvs: np.ndarray,
    face_uvs: np.ndarray,
    diffuse_img: Image.Image,
    icon_res: int = 128,
) -> Image.Image:
    """Render a 4x supersampled, studio-lit 3/4 item thumbnail directly from the baked low-poly mesh."""
    tex_rgb = np.asarray(diffuse_img.convert("RGB"), dtype=np.uint8)
    norms = ensure_unit_vertex_normals(mesh)
    hi_res = icon_res * 4
    hi = _rasterize_mesh_icon(
        hi_res,
        mesh.vertices.astype(np.float32),
        mesh.faces.astype(np.int32),
        norms,
        uvs,
        face_uvs,
        tex_rgb,
    )
    alpha = hi[:, :, 3]
    ys, xs = np.where(alpha > 8)
    img_hi = Image.fromarray(hi, "RGBA")
    if len(xs) > 0:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        side = max(bw, bh)
        pad = max(4, int(math.ceil(side * 0.06)))
        canvas_sz = side + 2 * pad
        canvas = Image.new("RGBA", (canvas_sz, canvas_sz), (0, 0, 0, 0))
        crop = img_hi.crop((x0, y0, x1 + 1, y1 + 1))
        ox = (canvas_sz - bw) // 2
        oy = (canvas_sz - bh) // 2
        canvas.paste(crop, (ox, oy))
        return canvas.resize((icon_res, icon_res), Image.Resampling.LANCZOS)
    return img_hi.resize((icon_res, icon_res), Image.Resampling.LANCZOS)


# ==============================================================================
# 5. Bedrock `poly_mesh` Exporter (`MCPE-186053` Safe 4-Vertex Degenerate Quads)
# ==============================================================================
def write_bedrock_polymesh_geo(
    mesh: trimesh.Trimesh,
    uvs: np.ndarray,
    face_uvs: np.ndarray,
    output_geo: Path,
    geometry_id: str,
    atlas_res: int = 2048,
    target_size: float = 24.0,
) -> None:
    """Export cleaned low-poly mesh to Bedrock `poly_mesh` using 4-vertex degenerate quads."""
    verts = mesh.vertices.astype(np.float32).copy()
    v_min = verts.min(axis=0)
    v_max = verts.max(axis=0)
    center_xz = 0.5 * (v_min + v_max)
    verts[:, 0] -= center_xz[0]
    verts[:, 2] -= center_xz[2]
    span = max(float((v_max - v_min).max()), 1e-5)
    scale = target_size / span
    verts *= scale
    verts[:, 1] -= float(verts[:, 1].min()) - 0.15
    center_y = 0.5 * (float(verts[:, 1].min()) + float(verts[:, 1].max()))

    # Convert from right-handed mesh space to Bedrock's left-handed entity model space
    # (world_x = -model_x, world_y = model_y, world_z = model_z). Negating X on positions
    # and normals ensures triangles are CCW (front-facing) in Minecraft world space under
    # Vibrant Visuals / Ray Tracing while keeping the gem un-mirrored and normals outward.
    verts[:, 0] = -verts[:, 0]
    normals = ensure_unit_vertex_normals(mesh).copy()
    normals[:, 0] = -normals[:, 0]
    mesh_positions = [[round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)] for v in verts]
    mesh_normals = [[round(float(n[0]), 4), round(float(n[1]), 4), round(float(n[2]), 4)] for n in normals]
    mesh_uvs = [[round(float(uv[0]), 6), round(float(uv[1]), 6)] for uv in uvs]

    faces = mesh.faces
    polys = [
        [
            [int(i0), int(i0), int(u0)],
            [int(i1), int(i1), int(u1)],
            [int(i2), int(i2), int(u2)],
            [int(i2), int(i2), int(u2)],
        ]
        for (i0, i1, i2), (u0, u1, u2) in zip(faces, face_uvs)
    ]

    geo_json = {
        "format_version": "1.12.0",
        "minecraft:geometry": [
            {
                "description": {
                    "identifier": geometry_id,
                    "texture_width": atlas_res,
                    "texture_height": atlas_res,
                    "visible_bounds_width": 6,
                    "visible_bounds_height": 6,
                    "visible_bounds_offset": [0, 1.5, 0],
                },
                "bones": [
                    {"name": "root", "pivot": [0, 0, 0]},
                    {
                        "name": "gem_mesh",
                        "parent": "root",
                        "pivot": [0, round(center_y, 3), 0],
                        "poly_mesh": {
                            "normalized_uvs": True,
                            "positions": mesh_positions,
                            "normals": mesh_normals,
                            "uvs": mesh_uvs,
                            "polys": polys,
                        },
                    },
                ],
            }
        ],
    }
    output_geo.parent.mkdir(parents=True, exist_ok=True)
    output_geo.write_text(json.dumps(geo_json, separators=(",", ":")), encoding="utf-8")


# ==============================================================================
# 6. Pure-Python Kaydara Binary FBX v7400 Writer (`.fbx` + `_diffuse.png`)
# ==============================================================================
def _fbx_prop(ptype: str, val) -> bytes:
    if ptype == "Y":
        return b"Y" + struct.pack("<h", int(val))
    if ptype == "I":
        return b"I" + struct.pack("<i", int(val))
    if ptype == "L":
        return b"L" + struct.pack("<q", int(val))
    if ptype == "F":
        return b"F" + struct.pack("<f", float(val))
    if ptype == "D":
        return b"D" + struct.pack("<d", float(val))
    if ptype == "S":
        raw = val.encode("utf-8") if isinstance(val, str) else val
        return b"S" + struct.pack("<I", len(raw)) + raw
    if ptype == "R":
        return b"R" + struct.pack("<I", len(val)) + val
    if ptype in ("d", "i", "f"):
        dt = {"d": np.float64, "i": np.int32, "f": np.float32}[ptype]
        arr = np.ascontiguousarray(val, dtype=dt).ravel()
        raw = arr.tobytes()
        comp = zlib.compress(raw, level=6)
        use_comp = len(comp) < len(raw)
        payload = comp if use_comp else raw
        enc = 1 if use_comp else 0
        return ptype.encode("ascii") + struct.pack("<III", len(arr), enc, len(payload)) + payload
    raise ValueError(f"Unsupported FBX property type {ptype!r}")


def _fbx_node(
    name: str,
    props: list[tuple[str, object]] | None = None,
    children: list[bytes] | None = None,
    offset: int = 0,
) -> bytes:
    """Serialize one FBX v7400 node (32-bit offsets) at exact byte position `offset`."""
    name_b = name.encode("utf-8")
    prop_b = b"".join(_fbx_prop(t, v) for t, v in (props or []))
    hdr_len = 13 + len(name_b)

    child_buf = bytearray()
    if children:
        cur_off = offset + hdr_len + len(prop_b)
        for ch_name, ch_props, ch_kids in children:
            ch_bytes = _fbx_node(ch_name, ch_props, ch_kids, offset=cur_off)
            child_buf.extend(ch_bytes)
            cur_off += len(ch_bytes)
        # Every non-empty nested block ends with a 13-byte null sentinel
        child_buf.extend(b"\x00" * 13)

    end_off = offset + hdr_len + len(prop_b) + len(child_buf)
    header = struct.pack("<IIIB", end_off, len(props or []), len(prop_b), len(name_b)) + name_b
    return header + prop_b + bytes(child_buf)


def _fbx_p70_int(name: str, val: int):
    return ("P", [("S", name), ("S", "int"), ("S", "Integer"), ("S", ""), ("I", val)], None)


def _fbx_p70_enum(name: str, val: int):
    return ("P", [("S", name), ("S", "enum"), ("S", ""), ("S", ""), ("I", val)], None)


def _fbx_p70_float(name: str, val: float):
    return ("P", [("S", name), ("S", "float"), ("S", ""), ("S", "A"), ("D", val)], None)


def _fbx_p70_color(name: str, r: float, g: float, b: float):
    return ("P", [("S", name), ("S", "Color"), ("S", ""), ("S", "A"), ("D", r), ("D", g), ("D", b)], None)


def _fbx_p70_vec3(name: str, label: str, x: float, y: float, z: float):
    return ("P", [("S", name), ("S", label), ("S", ""), ("S", "A"), ("D", x), ("D", y), ("D", z)], None)


def write_binary_fbx(
    mesh: trimesh.Trimesh,
    uvs: np.ndarray,
    face_uvs: np.ndarray,
    diffuse_img: Image.Image,
    output_fbx: Path,
    normal_img: Image.Image | None = None,
    target_extent: float | None = 2.0,
) -> tuple[Path, Path]:
    """
    Export cleaned low-poly mesh, UVs, and paired diffuse texture to Kaydara Binary FBX v7400.

    Saves `<stem>.fbx` and `<stem>_diffuse.png` in the same directory (plus `<stem>_normal.png`
    if `normal_img` is provided). Coordinates are centered on XZ resting at Y=0 in standard
    right-handed Y-up FBX space (`UpAxis=1`, `FrontAxis=2`, `CoordAxis=0`).
    Returns `(fbx_path, diffuse_path)`.
    """
    output_fbx = Path(output_fbx)
    output_fbx.parent.mkdir(parents=True, exist_ok=True)
    stem = output_fbx.stem
    diffuse_path = output_fbx.with_name(f"{stem}_diffuse.png")
    diffuse_img.convert("RGBA").save(diffuse_path, optimize=True)
    if normal_img is not None:
        normal_path = output_fbx.with_name(f"{stem}_normal.png")
        normal_img.convert("RGBA").save(normal_path, optimize=True)

    verts = mesh.vertices.astype(np.float64).copy()
    v_min = verts.min(axis=0)
    v_max = verts.max(axis=0)
    center_xz = 0.5 * (v_min + v_max)
    verts[:, 0] -= center_xz[0]
    verts[:, 2] -= center_xz[2]
    if target_extent is not None:
        span = max(float((v_max - v_min).max()), 1e-5)
        verts *= target_extent / span
    verts[:, 1] -= float(verts[:, 1].min())

    normals = ensure_unit_vertex_normals(mesh).astype(np.float64)
    faces = mesh.faces.astype(np.int32)
    pvi = faces.copy()
    pvi[:, 2] = ~pvi[:, 2]
    fuv_flat = face_uvs.astype(np.int32).ravel()

    # Deterministic 64-bit object IDs
    doc_id = 1000001
    geo_id = 1000101
    model_id = 1000201
    mat_id = 1000301
    tex_id = 1000401
    video_id = 1000501

    tex_rel = diffuse_path.name
    mat_name = f"{stem}_Material"

    top_nodes = [
        (
            "FBXHeaderExtension",
            [],
            [
                ("FBXHeaderVersion", [("I", 1003)], None),
                ("FBXVersion", [("I", 7400)], None),
                ("EncryptionType", [("I", 0)], None),
                (
                    "CreationTimeStamp",
                    [],
                    [
                        ("Version", [("I", 1000)], None),
                        ("Year", [("I", 2026)], None),
                        ("Month", [("I", 1)], None),
                        ("Day", [("I", 1)], None),
                        ("Hour", [("I", 0)], None),
                        ("Minute", [("I", 0)], None),
                        ("Second", [("I", 0)], None),
                        ("Millisecond", [("I", 0)], None),
                    ],
                ),
                ("Creator", [("S", "splat2mc FBX Exporter")], None),
            ],
        ),
        ("FileId", [("R", b"splat2mc_fbx_file_id")], None),
        ("CreationTime", [("S", "2026-01-01 00:00:00:000")], None),
        ("Creator", [("S", "splat2mc FBX Exporter")], None),
        (
            "GlobalSettings",
            [],
            [
                ("Version", [("I", 1000)], None),
                (
                    "Properties70",
                    [],
                    [
                        _fbx_p70_int("UpAxis", 1),
                        _fbx_p70_int("UpAxisSign", 1),
                        _fbx_p70_int("FrontAxis", 2),
                        _fbx_p70_int("FrontAxisSign", 1),
                        _fbx_p70_int("CoordAxis", 0),
                        _fbx_p70_int("CoordAxisSign", 1),
                        _fbx_p70_int("OriginalUpAxis", 1),
                        _fbx_p70_int("OriginalUpAxisSign", 1),
                        ("P", [("S", "UnitScaleFactor"), ("S", "double"), ("S", "Number"), ("S", ""), ("D", 100.0)], None),
                    ],
                ),
            ],
        ),
        (
            "Documents",
            [],
            [
                ("Count", [("I", 1)], None),
                (
                    "Document",
                    [("L", doc_id), ("S", "Scene"), ("S", "Scene")],
                    [
                        ("Properties70", [], [("P", [("S", "SourceObject"), ("S", "object"), ("S", ""), ("S", "")], None)]),
                        ("RootNode", [("L", 0)], None),
                    ],
                ),
            ],
        ),
        ("References", [], None),
        (
            "Definitions",
            [],
            [
                ("Version", [("I", 100)], None),
                ("Count", [("I", 6)], None),
                ("ObjectType", [("S", "GlobalSettings")], [("Count", [("I", 1)], None)]),
                ("ObjectType", [("S", "Model")], [("Count", [("I", 1)], None)]),
                ("ObjectType", [("S", "Geometry")], [("Count", [("I", 1)], None)]),
                ("ObjectType", [("S", "Material")], [("Count", [("I", 1)], None)]),
                ("ObjectType", [("S", "Texture")], [("Count", [("I", 1)], None)]),
                ("ObjectType", [("S", "Video")], [("Count", [("I", 1)], None)]),
            ],
        ),
        (
            "Objects",
            [],
            [
                (
                    "Geometry",
                    [("L", geo_id), ("S", f"{stem}\x00\x01Geometry"), ("S", "Mesh")],
                    [
                        ("Vertices", [("d", verts)], None),
                        ("PolygonVertexIndex", [("i", pvi)], None),
                        ("GeometryVersion", [("I", 124)], None),
                        (
                            "LayerElementNormal",
                            [("I", 0)],
                            [
                                ("Version", [("I", 102)], None),
                                ("Name", [("S", "")], None),
                                ("MappingInformationType", [("S", "ByVertice")], None),
                                ("ReferenceInformationType", [("S", "Direct")], None),
                                ("Normals", [("d", normals)], None),
                            ],
                        ),
                        (
                            "LayerElementUV",
                            [("I", 0)],
                            [
                                ("Version", [("I", 101)], None),
                                ("Name", [("S", "UVMap")], None),
                                ("MappingInformationType", [("S", "ByPolygonVertex")], None),
                                ("ReferenceInformationType", [("S", "IndexToDirect")], None),
                                ("UV", [("d", uvs.astype(np.float64))], None),
                                ("UVIndex", [("i", fuv_flat)], None),
                            ],
                        ),
                        (
                            "LayerElementMaterial",
                            [("I", 0)],
                            [
                                ("Version", [("I", 101)], None),
                                ("Name", [("S", "")], None),
                                ("MappingInformationType", [("S", "AllSame")], None),
                                ("ReferenceInformationType", [("S", "IndexToDirect")], None),
                                ("Materials", [("i", np.array([0], dtype=np.int32))], None),
                            ],
                        ),
                        (
                            "Layer",
                            [("I", 0)],
                            [
                                ("Version", [("I", 100)], None),
                                ("LayerElement", [], [("Type", [("S", "LayerElementNormal")], None), ("TypedIndex", [("I", 0)], None)]),
                                ("LayerElement", [], [("Type", [("S", "LayerElementUV")], None), ("TypedIndex", [("I", 0)], None)]),
                                ("LayerElement", [], [("Type", [("S", "LayerElementMaterial")], None), ("TypedIndex", [("I", 0)], None)]),
                            ],
                        ),
                    ],
                ),
                (
                    "Model",
                    [("L", model_id), ("S", f"{stem}\x00\x01Model"), ("S", "Mesh")],
                    [
                        ("Version", [("I", 232)], None),
                        (
                            "Properties70",
                            [],
                            [
                                _fbx_p70_vec3("Lcl Translation", "Lcl Translation", 0.0, 0.0, 0.0),
                                _fbx_p70_vec3("Lcl Rotation", "Lcl Rotation", 0.0, 0.0, 0.0),
                                _fbx_p70_vec3("Lcl Scaling", "Lcl Scaling", 1.0, 1.0, 1.0),
                            ],
                        ),
                        ("Shading", [("I", 1)], None),
                        ("Culling", [("S", "CullingOff")], None),
                    ],
                ),
                (
                    "Material",
                    [("L", mat_id), ("S", f"{mat_name}\x00\x01Material"), ("S", "")],
                    [
                        ("Version", [("I", 102)], None),
                        ("ShadingModel", [("S", "phong")], None),
                        ("MultiLayer", [("I", 0)], None),
                        (
                            "Properties70",
                            [],
                            [
                                _fbx_p70_color("AmbientColor", 1.0, 1.0, 1.0),
                                _fbx_p70_color("DiffuseColor", 1.0, 1.0, 1.0),
                                _fbx_p70_float("DiffuseFactor", 1.0),
                                _fbx_p70_color("SpecularColor", 0.05, 0.05, 0.05),
                                _fbx_p70_float("SpecularFactor", 0.05),
                                _fbx_p70_float("ShininessExponent", 8.0),
                                ("P", [("S", "Opacity"), ("S", "double"), ("S", "Number"), ("S", ""), ("D", 1.0)], None),
                            ],
                        ),
                    ],
                ),
                (
                    "Video",
                    [("L", video_id), ("S", f"{tex_rel}\x00\x01Video"), ("S", "Clip")],
                    [
                        ("Type", [("S", "Clip")], None),
                        ("Properties70", [], None),
                        ("UseMipMap", [("I", 0)], None),
                        ("Filename", [("S", tex_rel)], None),
                        ("RelativeFilename", [("S", tex_rel)], None),
                    ],
                ),
                (
                    "Texture",
                    [("L", tex_id), ("S", f"{tex_rel}\x00\x01Texture"), ("S", "")],
                    [
                        ("Type", [("S", "TextureVideoClip")], None),
                        ("Version", [("I", 202)], None),
                        ("TextureName", [("S", f"{tex_rel}\x00\x01Texture")], None),
                        (
                            "Properties70",
                            [],
                            [
                                _fbx_p70_enum("CurrentTextureBlendMode", 0),
                                ("P", [("S", "UVSet"), ("S", "KString"), ("S", ""), ("S", ""), ("S", "UVMap")], None),
                                _fbx_p70_int("UseMaterial", 1),
                            ],
                        ),
                        ("Media", [("S", f"{tex_rel}\x00\x01Video")], None),
                        ("FileName", [("S", tex_rel)], None),
                        ("RelativeFilename", [("S", tex_rel)], None),
                        ("ModelUVTranslation", [("D", 0.0), ("D", 0.0)], None),
                        ("ModelUVScaling", [("D", 1.0), ("D", 1.0)], None),
                        ("Texture_Alpha_Source", [("S", "None")], None),
                        ("Cropping", [("I", 0), ("I", 0), ("I", 0), ("I", 0)], None),
                    ],
                ),
            ],
        ),
        (
            "Connections",
            [],
            [
                ("C", [("S", "OO"), ("L", model_id), ("L", 0)], None),
                ("C", [("S", "OO"), ("L", geo_id), ("L", model_id)], None),
                ("C", [("S", "OO"), ("L", mat_id), ("L", model_id)], None),
                ("C", [("S", "OP"), ("L", tex_id), ("L", mat_id), ("S", "DiffuseColor")], None),
                ("C", [("S", "OO"), ("L", video_id), ("L", tex_id)], None),
            ],
        ),
        ("Takes", [], [("Current", [("S", "")], None)]),
    ]

    buf = bytearray()
    # 27-byte Kaydara Binary FBX v7400 header
    buf.extend(b"Kaydara FBX Binary  \x00\x1a\x00")
    buf.extend(struct.pack("<I", 7400))

    for n_name, n_props, n_kids in top_nodes:
        buf.extend(_fbx_node(n_name, n_props, n_kids, offset=len(buf)))

    # Top-level 13-byte null terminator
    buf.extend(b"\x00" * 13)

    # Standard Kaydara footer (footer_id + 16-byte alignment pad + version + 120 zeros + magic)
    buf.extend(b"\xfa\xbc\xa8\x09\xd2\xc9\xd7\x65\xb0\x70\xfa\x81\x1a\xfb\x2b\x7f")
    pad_len = ((-len(buf)) % 16) or 16
    buf.extend(b"\x00" * pad_len)
    buf.extend(struct.pack("<II", 0, 7400))
    buf.extend(b"\x00" * 116)
    buf.extend(bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b"))

    output_fbx.write_bytes(bytes(buf))
    return output_fbx, diffuse_path
