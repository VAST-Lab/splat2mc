"""Validation suite for the 3-tier splat2mc Bedrock Add-On packs."""

import json
from pathlib import Path
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pack_01_imposter_quality_tiers_and_angle_pinning():
    pack_dir = REPO_ROOT / "bedrock" / "01_SplatImposter_Pack"
    bp_dir = pack_dir / "SplatImposter_BP"
    rp_dir = pack_dir / "SplatImposter_RP"

    bp_man = json.loads((bp_dir / "manifest.json").read_text(encoding="utf-8"))
    rp_man = json.loads((rp_dir / "manifest.json").read_text(encoding="utf-8"))
    assert bp_man["header"]["uuid"] == rp_man["dependencies"][0]["uuid"]
    assert any(d.get("module_name") == "@minecraft/server-ui" for d in bp_man["dependencies"])
    assert (bp_dir / "items" / "imposter_menu.json").exists()
    assert not (rp_dir / "attachables").exists()

    assert not (rp_dir / "textures" / "entity" / "spritesheet.png").exists()

    entity_rp = json.loads((rp_dir / "entity" / "imposter.entity.json").read_text(encoding="utf-8"))
    pre_anim = entity_rp["minecraft:client_entity"]["description"]["scripts"]["pre_animation"]
    n_tiers = 2 if "v.tier = math.mod(query.variant, 2);" in pre_anim else 1
    assert f"v.tier = math.mod(query.variant, {n_tiers});" in pre_anim

    ply_count = len(list((REPO_ROOT / "source").glob("*.ply"))) or 2
    tier_sizes = [(3072, 1280), (8192, 4864)] if n_tiers == 2 else [(8192, 4864)]
    expected_sizes = tier_sizes * ply_count

    for i, exp_size in enumerate(expected_sizes):
        atlas_path = rp_dir / "textures" / "entity" / f"spritesheet_{i}.png"
        icon_path = rp_dir / "textures" / "items" / f"gem_{i}.png"
        assert atlas_path.exists()
        assert icon_path.exists()
        with Image.open(atlas_path) as img:
            assert img.size == exp_size, f"Variant {i} atlas size mismatch: {img.size} != {exp_size}"

    assert not (rp_dir / "textures" / "entity" / f"spritesheet_{len(expected_sizes)}.png").exists()

    anim = json.loads((rp_dir / "animations" / "imposter.animation.json").read_text(encoding="utf-8"))
    rot = anim["animations"]["animation.imposter.align_to_baked_frame"]["bones"]["body"]["rotation"]
    assert rot == ["v.snapped_pitch", "v.snapped_yaw", 0]

    geo = json.loads((rp_dir / "models" / "entity" / "imposter.geo.json").read_text(encoding="utf-8"))
    cube_uv = geo["minecraft:geometry"][0]["bones"][1]["cubes"][0]["uv"]
    assert "north" in cube_uv and "south" in cube_uv

    main_js = (bp_dir / "scripts" / "main.js").read_text(encoding="utf-8")
    assert "openGemMenu" in main_js
    assert "initPlayer" in main_js
    assert "printPackHelp" in main_js
    assert 'const CMD_PREFIX = "imposter";' in main_js


def _assert_single_component_degenerate_quad_pack(
    bp_dir: Path,
    rp_dir: Path,
    prefix: str,
    tex_prefix: str,
    variant_count: int,
    max_polys: int,
    expect_pbr: bool = True,
    check_no_black_holes: bool = False,
) -> None:
    from collections import deque
    import numpy as np

    assert not (rp_dir / "attachables").exists()
    assert not (rp_dir / "materials" / "entity.material").exists()

    rp_man = json.loads((rp_dir / "manifest.json").read_text(encoding="utf-8"))
    if expect_pbr:
        assert "pbr" in rp_man.get("capabilities", [])

    entity_bp = json.loads((bp_dir / "entities" / f"{prefix}.json").read_text(encoding="utf-8"))
    props = entity_bp["minecraft:entity"]["description"].get("properties", {})
    for pname in ("splat:yaw", "splat:pitch", "splat:scale", "splat:spin", "splat:studio_lit"):
        assert pname in props and props[pname].get("client_sync") is True

    entity_rp = json.loads((rp_dir / "entity" / f"{prefix}.entity.json").read_text(encoding="utf-8"))
    ce_desc = entity_rp["minecraft:client_entity"]["description"]
    assert ce_desc["materials"]["default"] == "entity_nocull"
    assert "display" in ce_desc.get("animations", {})
    assert any(isinstance(rc, dict) and f"controller.render.{prefix}_studio" in rc for rc in ce_desc["render_controllers"])

    rc_json = json.loads((rp_dir / "render_controllers" / f"{prefix}.render_controllers.json").read_text(encoding="utf-8"))
    rcs = rc_json["render_controllers"]
    assert f"controller.render.{prefix}" in rcs
    assert rcs[f"controller.render.{prefix}_studio"].get("ignore_lighting") is True

    anim_json = json.loads((rp_dir / "animations" / f"{prefix}.animation.json").read_text(encoding="utf-8"))
    assert f"animation.{prefix}.display" in anim_json["animations"]

    cov_list = []
    for i in range(variant_count):
        geo_path = rp_dir / "models" / "entity" / f"{prefix}_{i}.geo.json"
        tex_path = rp_dir / "textures" / "entity" / f"{tex_prefix}_{i}.png"
        icon_path = rp_dir / "textures" / "items" / f"{prefix}_{i}.png"
        normal_path = rp_dir / "textures" / "entity" / f"{tex_prefix}_{i}_normal.png"
        mer_path = rp_dir / "textures" / "entity" / f"{tex_prefix}_{i}_mer.png"
        tset_path = rp_dir / "textures" / "entity" / f"{tex_prefix}_{i}.texture_set.json"
        assert geo_path.exists()
        assert tex_path.exists()
        assert icon_path.exists()

        with Image.open(tex_path) as im_tex:
            tex_size = im_tex.size
            tex_arr = np.asarray(im_tex.convert("RGB"), dtype=np.uint8)

        if expect_pbr:
            assert normal_path.exists(), f"Missing normal map {normal_path}"
            assert mer_path.exists(), f"Missing MER map {mer_path}"
            assert tset_path.exists(), f"Missing texture_set {tset_path}"
            with Image.open(normal_path) as im_nrm:
                assert im_nrm.mode == "RGB"
                assert im_nrm.size == tex_size
            with Image.open(mer_path) as im_mer:
                assert im_mer.mode == "RGB"
                assert im_mer.size == tex_size
            tset = json.loads(tset_path.read_text(encoding="utf-8"))["minecraft:texture_set"]
            assert tset["color"] == f"{tex_prefix}_{i}"
            assert tset["normal"] == f"{tex_prefix}_{i}_normal"
            assert tset["metalness_emissive_roughness"] == f"{tex_prefix}_{i}_mer"

        geo = json.loads(geo_path.read_text(encoding="utf-8"))["minecraft:geometry"][0]
        desc = geo["description"]
        assert desc["visible_bounds_width"] >= 6
        assert desc["visible_bounds_height"] >= 6
        assert geo["bones"][1]["name"] == "gem_mesh"
        pm = geo["bones"][1]["poly_mesh"]
        n_pos = len(pm["positions"])
        n_uv = len(pm["uvs"])
        polys = pm["polys"]
        assert 0 < n_pos < 65536
        assert 0 < n_uv < 65536
        assert 0 < len(polys) <= max_polys
        # Every polygon must be a 4-vertex degenerate quad (prevents MCPE-186053)
        assert all(len(poly) == 4 and poly[2][0] == poly[3][0] for poly in polys)
        for u, v in pm["uvs"]:
            assert -1e-6 <= u <= 1.0 + 1e-6 and -1e-6 <= v <= 1.0 + 1e-6

        # Zero unreferenced vertices & single connected component (no floating tris/verts)
        adj: list[list[int]] = [[] for _ in range(n_pos)]
        used: set[int] = set()
        for poly in polys:
            a, b, c = poly[0][0], poly[1][0], poly[2][0]
            used.update((a, b, c))
            adj[a].extend((b, c))
            adj[b].extend((a, c))
            adj[c].extend((a, b))
        assert len(used) == n_pos
        visited = {0}
        q = deque([0])
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        assert len(visited) == n_pos, f"Variant {i} has disconnected mesh pieces ({len(visited)}/{n_pos})"

        pos_arr = np.asarray(pm["positions"], dtype=np.float64)
        min_y = float(pos_arr[:, 1].min())
        max_y = float(pos_arr[:, 1].max())
        assert min_y <= 0.25, f"Variant {i} floats too high (min_y={min_y:.3f})"
        piv = geo["bones"][1]["pivot"]
        assert piv[0] == 0 and piv[2] == 0
        assert abs(float(piv[1]) - 0.5 * (min_y + max_y)) < 0.05

        tris_arr = np.asarray([[poly[0][0], poly[1][0], poly[2][0]] for poly in polys], dtype=np.int32)
        # Bedrock entity model space is left-handed (world_x = -model_x), so world-space
        # CCW front-facing triangles have negative signed volume in raw .geo.json coordinates.
        world_pos = pos_arr.copy()
        world_pos[:, 0] = -world_pos[:, 0]
        v0 = world_pos[tris_arr[:, 0]]
        v1 = world_pos[tris_arr[:, 1]]
        v2 = world_pos[tris_arr[:, 2]]
        world_signed_vol = float(np.sum(np.cross(v1 - v0, v2 - v0) * v0)) / 6.0
        assert world_signed_vol > 0.0, (
            f"Variant {i} has inverted/inside-out world-space winding (world_signed_vol={world_signed_vol:.3f})"
        )
        nrm_arr = np.asarray(pm["normals"], dtype=np.float64)
        rad = pos_arr - pos_arr.mean(axis=0)
        rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-8)
        assert float(np.mean(np.sum(nrm_arr * rad, axis=1))) > 0.0, (
            f"Variant {i} vertex normals point inward"
        )

        # Positive UV winding & packing coverage check
        uvs_arr = np.asarray(pm["uvs"], dtype=np.float64)
        fuv_arr = np.asarray([[poly[0][2], poly[1][2], poly[2][2]] for poly in polys], dtype=np.int32)
        u0, u1, u2 = uvs_arr[fuv_arr[:, 0]], uvs_arr[fuv_arr[:, 1]], uvs_arr[fuv_arr[:, 2]]
        uv_signed = 0.5 * ((u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (u1[:, 1] - u0[:, 1]) * (u2[:, 0] - u0[:, 0]))
        neg_uv = int(np.sum(uv_signed <= 0.0))
        assert neg_uv == 0, f"Variant {i} has {neg_uv} negative-area UV faces"
        cov = float(uv_signed.sum()) * 100.0
        assert cov >= 34.0, f"Variant {i} UV coverage too low ({cov:.1f}%)"
        cov_list.append(cov)

        if check_no_black_holes:
            W, H = tex_size
            c_uv = (u0 + u1 + u2) / 3.0
            tx = np.clip((c_uv[:, 0] * (W - 1)).astype(int), 0, W - 1)
            ty = np.clip(((1.0 - c_uv[:, 1]) * (H - 1)).astype(int), 0, H - 1)
            c_rgb = tex_arr[ty, tx]
            exact_blk = int(np.sum((c_rgb[:, 0] <= 1) & (c_rgb[:, 1] <= 1) & (c_rgb[:, 2] <= 1)))
            assert exact_blk == 0, f"Variant {i} still has {exact_blk} exact-black hole faces"

    mean_cov = sum(cov_list) / len(cov_list)
    assert mean_cov >= 45.0, f"Mean UV coverage {mean_cov:.1f}% < 45.0%"
    assert not (rp_dir / "models" / "entity" / f"{prefix}_{variant_count}.geo.json").exists()


def test_pack_02_splat_high_to_low_mesh():
    archive_dir = REPO_ROOT / "bedrock" / "_archive" / "mesh_converted_from_splat"
    assert (archive_dir / "SplatMesh_BP" / "manifest.json").exists()

    pack_dir = REPO_ROOT / "bedrock" / "02_SplatMesh_Pack"
    bp_dir = pack_dir / "SplatMesh_BP"
    rp_dir = pack_dir / "SplatMesh_RP"

    bp_man = json.loads((bp_dir / "manifest.json").read_text(encoding="utf-8"))
    rp_man = json.loads((rp_dir / "manifest.json").read_text(encoding="utf-8"))
    assert bp_man["header"]["uuid"] == rp_man["dependencies"][0]["uuid"]
    assert any(d.get("module_name") == "@minecraft/server-ui" for d in bp_man["dependencies"])
    assert (bp_dir / "items" / "polymesh_menu.json").exists()

    ply_files = sorted((REPO_ROOT / "gem_files" / "PLY_Reduced").glob("*.ply"), key=lambda p: p.name.lower())
    if not ply_files:
        ply_files = sorted((REPO_ROOT / "gem_files").glob("*.ply"), key=lambda p: p.name.lower())
    if not ply_files:
        ply_files = sorted((REPO_ROOT / "source").glob("*.ply"), key=lambda p: p.name.lower())

    _assert_single_component_degenerate_quad_pack(
        bp_dir, rp_dir, prefix="poly_gem", tex_prefix="poly_gem_tex",
        variant_count=len(ply_files), max_polys=16500, expect_pbr=True,
    )
    with Image.open(rp_dir / "textures" / "entity" / "poly_gem_tex_0.png") as tex0:
        assert tex0.size == (2048, 2048)

    main_js = (bp_dir / "scripts" / "main.js").read_text(encoding="utf-8")
    assert "openGemMenu" in main_js
    assert "openGemDisplayMenu" in main_js
    assert ":display" in main_js
    assert "initPlayer" in main_js
    assert 'const CMD_PREFIX = "polymesh";' in main_js

    for fbx_dir in (REPO_ROOT / "gem_files" / "FBX_Reduced", REPO_ROOT / "gem_files" / "FBX_Output"):
        if fbx_dir.exists() and any(fbx_dir.glob("*_splat.fbx")):
            for p in ply_files:
                assert (fbx_dir / f"{p.stem}_splat.fbx").exists()
                assert (fbx_dir / f"{p.stem}_splat_diffuse.png").exists()


def test_pack_03_full_gs_pack():
    pack_dir = REPO_ROOT / "bedrock" / "03_SplatRenderer_Pack"
    bp_dir = pack_dir / "SplatRenderer_BP"
    rp_dir = pack_dir / "SplatRenderer_RP"

    bp_man = json.loads((bp_dir / "manifest.json").read_text(encoding="utf-8"))
    rp_man = json.loads((rp_dir / "manifest.json").read_text(encoding="utf-8"))
    assert bp_man["header"]["uuid"] == rp_man["dependencies"][0]["uuid"]
    assert any(d.get("module_name") == "@minecraft/server-ui" for d in bp_man["dependencies"])
    assert (bp_dir / "items" / "splat_menu.json").exists()
    assert not (rp_dir / "attachables").exists()

    for i in range(6):
        geo_path = rp_dir / "models" / "entity" / f"splat_cloud_{i}.geo.json"
        tex_path = rp_dir / "textures" / "entity" / f"splat_cloud_{i}.png"
        assert geo_path.exists()
        assert tex_path.exists()
        geo = json.loads(geo_path.read_text(encoding="utf-8"))["minecraft:geometry"][0]
        bones = {b["name"]: b for b in geo["bones"]}
        assert "core_0" in bones and "s_0" in bones

    main_js = (bp_dir / "scripts" / "main.js").read_text(encoding="utf-8")
    assert "openGemMenu" in main_js
    assert "initPlayer" in main_js
    assert 'const CMD_PREFIX = "splat";' in main_js
    assert "/scriptevent sample:run" in main_js


def test_pack_04_fbx_mesh_pack():
    pack_dir = REPO_ROOT / "bedrock" / "04_FBXMesh_Pack"
    bp_dir = pack_dir / "FBXMesh_BP"
    rp_dir = pack_dir / "FBXMesh_RP"

    bp_man = json.loads((bp_dir / "manifest.json").read_text(encoding="utf-8"))
    rp_man = json.loads((rp_dir / "manifest.json").read_text(encoding="utf-8"))
    assert bp_man["header"]["uuid"] == rp_man["dependencies"][0]["uuid"]
    assert any(d.get("module_name") == "@minecraft/server-ui" for d in bp_man["dependencies"])
    assert (bp_dir / "items" / "fbxmesh_menu.json").exists()

    fbx_files = sorted((REPO_ROOT / "gem_files" / "FBX_Source").glob("*.fbx"), key=lambda p: p.name.lower())
    if not fbx_files:
        fbx_files = sorted((REPO_ROOT / "gem_files" / "FBX").glob("*.fbx"), key=lambda p: p.name.lower())
    variant_count = len(fbx_files) if fbx_files else len(list((rp_dir / "models" / "entity").glob("fbx_gem_*.geo.json")))
    assert variant_count >= 6
    _assert_single_component_degenerate_quad_pack(
        bp_dir, rp_dir, prefix="fbx_gem", tex_prefix="fbx_gem_tex",
        variant_count=variant_count, max_polys=16500, expect_pbr=True, check_no_black_holes=True,
    )

    main_js = (bp_dir / "scripts" / "main.js").read_text(encoding="utf-8")
    assert "openGemMenu" in main_js
    assert "openGemDisplayMenu" in main_js
    assert ":display" in main_js
    assert "initPlayer" in main_js
    assert 'const CMD_PREFIX = "fbxmesh";' in main_js

    for fbx_dir in (REPO_ROOT / "gem_files" / "FBX_Reduced", REPO_ROOT / "gem_files" / "FBX_Output"):
        if fbx_files and fbx_dir.exists() and any(fbx_dir.glob("*.fbx")):
            for p in fbx_files:
                assert (fbx_dir / f"{p.stem}.fbx").exists()
                assert (fbx_dir / f"{p.stem}_diffuse.png").exists()


def test_interactive_pack_and_tier_selectors(tmp_path):
    import sys
    import numpy as np
    import trimesh

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    from build_all_packs import resolve_pack_selection
    from build_fbx_pack import FBX_TIERS
    from build_imposter_pack import QUALITY_TIERS, _molang_tier_switch
    from build_mesh_pack import MESH_TIERS
    from build_splat_pack import SPLAT_TIERS
    from export_fbx_mesh import load_fbx_mesh
    from mesh_bake_utils import (
        blend_micro_normals_from_diffuse,
        decimate_and_clean_mesh,
        inpaint_black_holes_3d,
        unwrap_connected_charts,
        write_bedrock_polymesh_geo,
        write_binary_fbx,
    )
    from pack_utils import reset_pack_directory, resolve_tier_selection, write_install_cmd

    # Pack selector defaults to 01 + 02; supports explicit combinations and 'all'
    assert resolve_pack_selection("") == ["01", "02"]
    assert resolve_pack_selection("2,3") == ["02", "03"]
    assert resolve_pack_selection("4") == ["04"]
    assert resolve_pack_selection("fbx") == ["04"]
    assert resolve_pack_selection("all") == ["01", "02", "03", "04"]

    # Default quality tier for each pack is single medium tier
    imp_default = resolve_tier_selection(QUALITY_TIERS, "", ["med"])
    assert [t["key"] for t in imp_default] == ["med"]
    assert _molang_tier_switch(imp_default, "cols") == "32.0"

    mesh_default = resolve_tier_selection(MESH_TIERS, "", ["med"])
    assert [t["key"] for t in mesh_default] == ["med"]

    splat_default = resolve_tier_selection(SPLAT_TIERS, "", ["1500"])
    assert [t["key"] for t in splat_default] == ["1500"]

    fbx_default = resolve_tier_selection(FBX_TIERS, "", ["med"])
    assert [t["key"] for t in fbx_default] == ["med"]

    assert len(resolve_tier_selection(QUALITY_TIERS, "1,2", ["med"])) == 2
    assert len(resolve_tier_selection(MESH_TIERS, "all", ["med"])) == 3
    assert len(resolve_tier_selection(FBX_TIERS, "all", ["med"])) == 3

    # Positive UV winding & Binary FBX auto-UpAxis round-trip
    box = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    b_uv, b_fuv = unwrap_connected_charts(box, atlas_res=128)
    u0, u1, u2 = b_uv[b_fuv[:, 0]], b_uv[b_fuv[:, 1]], b_uv[b_fuv[:, 2]]
    uv_signed = 0.5 * ((u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (u1[:, 1] - u0[:, 1]) * (u2[:, 0] - u0[:, 0]))
    assert np.all(uv_signed > 0.0)

    # Micro-edge welding eliminates razor slivers & preserves watertightness + positive JSON UVs
    micro_v = box.vertices.copy()
    micro_f = box.faces.copy()
    a_v, b_v = int(micro_f[0, 0]), int(micro_f[0, 1])
    micro_v[b_v] = micro_v[a_v] + np.array([1e-5, 0.0, 0.0])
    cleaned = decimate_and_clean_mesh(micro_v, micro_f, target_tris=len(micro_f) + 10, smooth_iters=0)
    assert cleaned.is_watertight
    c_uv, c_fuv = unwrap_connected_charts(cleaned, atlas_res=256)
    micro_geo_path = tmp_path / "micro_edge.geo.json"
    write_bedrock_polymesh_geo(cleaned, c_uv, c_fuv, micro_geo_path, "geometry.test.micro", atlas_res=256)
    micro_geo = json.loads(micro_geo_path.read_text(encoding="utf-8"))["minecraft:geometry"][0]
    micro_pm = next(b["poly_mesh"] for b in micro_geo["bones"] if "poly_mesh" in b)
    m_uvs = np.asarray(micro_pm["uvs"], dtype=np.float64)
    m_fuv = np.asarray([[p[0][2], p[1][2], p[2][2]] for p in micro_pm["polys"]], dtype=np.int32)
    mu0, mu1, mu2 = m_uvs[m_fuv[:, 0]], m_uvs[m_fuv[:, 1]], m_uvs[m_fuv[:, 2]]
    m_det = 0.5 * ((mu1[:, 0] - mu0[:, 0]) * (mu2[:, 1] - mu0[:, 1]) - (mu1[:, 1] - mu0[:, 1]) * (mu2[:, 0] - mu0[:, 0]))
    assert int(np.sum(m_det <= 0.0)) == 0
    m_pos = np.asarray(micro_pm["positions"], dtype=np.float64)
    m_nrm = np.asarray(micro_pm["normals"], dtype=np.float64)
    m_tris = np.asarray([[p[0][0], p[1][0], p[2][0]] for p in micro_pm["polys"]], dtype=np.int32)
    m_wpos = m_pos.copy()
    m_wpos[:, 0] = -m_wpos[:, 0]
    m_wvol = float(np.sum(np.cross(m_wpos[m_tris[:, 1]] - m_wpos[m_tris[:, 0]], m_wpos[m_tris[:, 2]] - m_wpos[m_tris[:, 0]]) * m_wpos[m_tris[:, 0]])) / 6.0
    assert m_wvol > 0.0
    m_rad = m_pos - m_pos.mean(axis=0)
    m_rad /= np.maximum(np.linalg.norm(m_rad, axis=1, keepdims=True), 1e-8)
    assert float(np.mean(np.sum(m_nrm * m_rad, axis=1))) > 0.0

    img = Image.new("RGBA", (128, 128), (10, 180, 220, 255))
    fbx_p, png_p = write_binary_fbx(box, b_uv, b_fuv, img, tmp_path / "gem_test.fbx")
    assert fbx_p.exists() and png_p.exists()
    rv, rf, ruv, rfuv = load_fbx_mesh(fbx_p, convert_zup=None)
    assert len(rv) == len(box.vertices)
    assert len(rf) == len(box.faces)
    assert ruv is not None and len(ruv) == len(b_uv)
    assert rfuv is not None and rfuv.shape == b_fuv.shape
    # Y-up round-trip preserves vertical bounds (resting at Y=0..2)
    assert abs(float(rv[:, 1].min())) < 1e-4 and float(rv[:, 1].max()) > 1.5

    # 3D black-hole inpainting restores synthetic untextured (0,0,0) patch to neighbor color
    gy, gx = np.mgrid[0:32, 0:32]
    pys = gy.ravel().astype(np.int32)
    pxs = gx.ravel().astype(np.int32)
    t_pos = np.column_stack([pxs.astype(np.float32), pys.astype(np.float32), np.zeros(len(pys), dtype=np.float32)])
    t_nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pys), 1))
    rgb_in = np.tile(np.array([[40, 180, 220]], dtype=np.uint8), (len(pys), 1))
    hole_box = (pys >= 10) & (pys <= 15) & (pxs >= 10) & (pxs <= 15)
    rgb_in[hole_box] = 0
    repaired, n_rep = inpaint_black_holes_3d(rgb_in, pys, pxs, t_pos, t_nrm, min_hole_px=12, atlas_res=32)
    assert n_rep == int(hole_box.sum())
    assert int(repaired[hole_box, 1].min()) > 150

    # DirectX Y- micro-normal sign check: bright square center -> top edge G < 128, bottom edge G > 128
    diff_arr = np.full((64, 64, 3), 60, dtype=np.uint8)
    diff_arr[20:44, 20:44] = 220
    mask_n = np.ones((64, 64), dtype=bool)
    nrm_dx = np.asarray(blend_micro_normals_from_diffuse(None, Image.fromarray(diff_arr, "RGB"), mask_n, strength=0.3, directx_y=True))
    assert int(nrm_dx[20, 32, 1]) < 128
    assert int(nrm_dx[43, 32, 1]) > 128

    # reset_pack_directory wipes stale files while preserving pack_icon.png and install scripts
    pack = tmp_path / "pack"
    (pack / "BP").mkdir(parents=True)
    (pack / "BP" / "pack_icon.png").write_bytes(b"ICON")
    (pack / "BP" / "stale.json").write_text("old", encoding="utf-8")
    (pack / "install.cmd").write_text("@echo custom install\n", encoding="utf-8")
    (pack / "helper.bat").write_text("@echo custom helper\n", encoding="utf-8")
    reset_pack_directory(pack, preserve_relpaths=["BP/pack_icon.png"])
    assert (pack / "BP" / "pack_icon.png").read_bytes() == b"ICON"
    assert not (pack / "BP" / "stale.json").exists()
    assert (pack / "install.cmd").read_text(encoding="utf-8") == "@echo custom install\n"
    assert (pack / "helper.bat").read_text(encoding="utf-8") == "@echo custom helper\n"

    # write_install_cmd leaves existing install.cmd untouched by default
    write_install_cmd(pack, "BP", "RP", "TestPack")
    assert (pack / "install.cmd").read_text(encoding="utf-8") == "@echo custom install\n"
    write_install_cmd(pack, "BP", "RP", "TestPack", overwrite=True)
    assert "TestPack" in (pack / "install.cmd").read_text(encoding="utf-8")
