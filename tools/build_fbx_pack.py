#!/usr/bin/env python3
"""
Interactive & CLI Builder for Pack 04: `bedrock/04_FBXMesh_Pack` (FBX High-to-Low Poly Bake).

Processes `gem_files/FBX/*.fbx` + `*_diffuse.png` scans into cleaned, single-component
low-poly Bedrock `poly_mesh` entities with tightly packed baked diffuse atlases
(and optional `--bake-normals` tangent-space PBR texture sets).
"""
import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numba
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_fbx_mesh import (
    bake_high_to_low_textures,
    decimate_and_clean_fbx,
    find_matching_diffuse,
    load_fbx_mesh,
    render_fbx_icon,
    unwrap_connected_charts,
    write_binary_fbx,
    write_fbx_bedrock_geo,
)
from mesh_bake_utils import (
    blend_micro_normals_from_diffuse,
    build_gem_mer_map,
    dilate_atlas,
    ensure_unit_vertex_normals,
    inpaint_black_holes_3d,
    rasterize_low_uv_chart,
    save_rgb_png,
    write_texture_set_json,
)
from pack_utils import (
    format_ply_display_name,
    generate_pack_script_js,
    prompt_quality_tiers,
    reset_pack_directory,
    resolve_tier_selection,
    write_catalog_item_json,
    write_install_cmd,
    write_json,
    write_mesh_display_client_assets,
    write_variant_entity_behavior_json,
)


# ==============================================================================
# Pack 04 Quality & Specification Settings
# ==============================================================================
FBX_SETTINGS = {
    "source_dir": "gem_files/FBX_Source",
    "fbx_out_dir": "gem_files/FBX_Reduced",
    "pack_dir": "bedrock/04_FBXMesh_Pack",
    "bp_name": "FBXMesh_BP",
    "rp_name": "FBXMesh_RP",
    "default_tiers": ["med"],  # Default to 16k-tri Medium bake per FBX gem
    "target_size": 24.0,
    "smooth_iters": 1,
    "icon_res": 128,
}

FBX_TIERS = [
    {
        "key": "low",
        "label": "Low: 6k tris",
        "tris": 6000,
        "atlas_res": 1024,
        "description": "Low (6,000 tris @ 1024px baked diffuse)",
        "is_primary": False,
    },
    {
        "key": "med",
        "label": "Med: 16k tris",
        "tris": 16000,
        "atlas_res": 2048,
        "description": "Medium (16,000 tris @ 2048px baked diffuse, recommended)",
        "is_primary": True,
    },
    {
        "key": "high",
        "label": "High: 28k tris",
        "tris": 28000,
        "atlas_res": 4096,
        "description": "High (28,000 tris @ 4096px baked diffuse, high polycount)",
        "is_primary": False,
    },
]


def discover_source_fbxs(source_dir: Path, fallback_dirs: list[Path] | None = None) -> list[Path]:
    if source_dir.exists():
        found = sorted(source_dir.glob("*.fbx"), key=lambda p: p.name.lower())
        if found:
            return found
    if fallback_dirs:
        for fdir in fallback_dirs:
            if fdir.exists():
                found = sorted(fdir.glob("*.fbx"), key=lambda p: p.name.lower())
                if found:
                    return found
    raise FileNotFoundError(f"No .fbx files found in {source_dir}")


@numba.njit(fastmath=True, nogil=True)
def _resample_uv_atlas_via_faces(
    atlas_res: int,
    faces: np.ndarray,
    new_uvs: np.ndarray,
    new_face_uvs: np.ndarray,
    old_uvs: np.ndarray,
    old_face_uvs: np.ndarray,
    old_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer diffuse texture from `old_uvs` to `new_uvs` via exact per-face barycentrics."""
    n_faces = len(faces)
    old_h, old_w = old_rgb.shape[0], old_rgb.shape[1]
    out_rgba = np.zeros((atlas_res, atlas_res, 4), dtype=np.uint8)
    mask = np.zeros((atlas_res, atlas_res), dtype=np.bool_)
    visited = np.zeros((atlas_res, atlas_res), dtype=np.uint8)

    for f_i in range(n_faces):
        nu0, nu1, nu2 = new_face_uvs[f_i, 0], new_face_uvs[f_i, 1], new_face_uvs[f_i, 2]
        ou0, ou1, ou2 = old_face_uvs[f_i, 0], old_face_uvs[f_i, 1], old_face_uvs[f_i, 2]

        ax = new_uvs[nu0, 0] * atlas_res
        ay = (1.0 - new_uvs[nu0, 1]) * atlas_res
        bx = new_uvs[nu1, 0] * atlas_res
        by = (1.0 - new_uvs[nu1, 1]) * atlas_res
        cx = new_uvs[nu2, 0] * atlas_res
        cy = (1.0 - new_uvs[nu2, 1]) * atlas_res

        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-8:
            continue
        inv_denom = 1.0 / denom

        min_x = max(0, int(math.floor(min(ax, min(bx, cx)) - 1.0)))
        max_x = min(atlas_res - 1, int(math.ceil(max(ax, max(bx, cx)) + 1.0)))
        min_y = max(0, int(math.floor(min(ay, min(by, cy)) - 1.0)))
        max_y = min(atlas_res - 1, int(math.ceil(max(ay, max(by, cy)) + 1.0)))

        ou0x, ou0y = old_uvs[ou0, 0], old_uvs[ou0, 1]
        ou1x, ou1y = old_uvs[ou1, 0], old_uvs[ou1, 1]
        ou2x, ou2y = old_uvs[ou2, 0], old_uvs[ou2, 1]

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
                if visited[py, px] >= level:
                    continue
                visited[py, px] = level
                mask[py, px] = True

                cw0 = max(0.0, w0)
                cw1 = max(0.0, w1)
                cw2 = max(0.0, w2)
                csum = cw0 + cw1 + cw2
                cw0 /= csum
                cw1 /= csum
                cw2 /= csum

                u = cw0 * ou0x + cw1 * ou1x + cw2 * ou2x
                v = cw0 * ou0y + cw1 * ou1y + cw2 * ou2y
                fx = min(float(old_w - 1), max(0.0, u * old_w - 0.5))
                fy = min(float(old_h - 1), max(0.0, (1.0 - v) * old_h - 0.5))
                x0 = int(math.floor(fx))
                y0 = int(math.floor(fy))
                x1 = min(old_w - 1, x0 + 1)
                y1 = min(old_h - 1, y0 + 1)
                dx = fx - x0
                dy = fy - y0
                w00 = (1.0 - dx) * (1.0 - dy)
                w10 = dx * (1.0 - dy)
                w01 = (1.0 - dx) * dy
                w11 = dx * dy

                for c in range(3):
                    val = (
                        float(old_rgb[y0, x0, c]) * w00
                        + float(old_rgb[y0, x1, c]) * w10
                        + float(old_rgb[y1, x0, c]) * w01
                        + float(old_rgb[y1, x1, c]) * w11
                    )
                    out_rgba[py, px, c] = min(255, max(0, int(val + 0.5)))
                out_rgba[py, px, 3] = 255

    return out_rgba, mask


def _write_fbx_pack_manifests_and_logic(
    repo_root: Path,
    pack_dir: Path,
    bp_dir: Path,
    rp_dir: Path,
    bp_name: str,
    rp_name: str,
    variants: list[dict],
    tier_desc: str,
    use_pbr: bool,
) -> None:
    """Write all BP/RP manifests, entity/item/script files, PBR metadata, and display controllers."""
    src_icon = repo_root / "bedrock" / "01_SplatImposter_Pack" / "SplatImposter_RP" / "pack_icon.png"
    if src_icon.exists():
        for dst in (bp_dir / "pack_icon.png", rp_dir / "pack_icon.png"):
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src_icon, dst)

    bp_uuid = "d4044991-61e0-49f1-9c2a-592837164501"
    rp_uuid = "e4044991-61e0-49f1-9c2a-592837164502"

    write_json(
        bp_dir / "manifest.json",
        {
            "format_version": 2,
            "header": {
                "name": "04 FBX High-to-Low Mesh Pack BP",
                "description": f"Tier 4: Photogrammetry FBX High-to-Low Poly Bake ({tier_desc})",
                "uuid": bp_uuid,
                "version": [1, 0, 0],
                "min_engine_version": [1, 21, 0],
            },
            "modules": [
                {
                    "description": "FBX baked mesh entities and items",
                    "type": "data",
                    "uuid": "d4044991-61e0-49f1-9c2a-592837164503",
                    "version": [1, 0, 0],
                },
                {
                    "description": "Spawn commands and pickup/placement logic",
                    "type": "script",
                    "language": "javascript",
                    "uuid": "d4044991-61e0-49f1-9c2a-592837164504",
                    "version": [1, 0, 0],
                    "entry": "scripts/main.js",
                },
            ],
            "dependencies": [
                {"module_name": "@minecraft/server", "version": "1.14.0"},
                {"module_name": "@minecraft/server-ui", "version": "1.3.0"},
                {"uuid": rp_uuid, "version": [1, 0, 0]},
            ],
        },
    )

    rp_manifest: dict[str, object] = {
        "format_version": 2,
        "header": {
            "name": "04 FBX High-to-Low Mesh Pack RP",
            "description": f"Tier 4: Photogrammetry FBX High-to-Low Poly Bake ({tier_desc})",
            "uuid": rp_uuid,
            "version": [1, 0, 0],
            "min_engine_version": [1, 21, 0],
        },
        "modules": [
            {
                "description": "Baked low-poly FBX meshes and textures",
                "type": "resources",
                "uuid": "e4044991-61e0-49f1-9c2a-592837164505",
                "version": [1, 0, 0],
            }
        ],
        "dependencies": [{"uuid": bp_uuid, "version": [1, 0, 0]}],
    }
    if use_pbr:
        rp_manifest["capabilities"] = ["pbr"]
    write_json(rp_dir / "manifest.json", rp_manifest)

    primary_variant = next((v["idx"] for v in variants if v["is_primary"]), 0)
    write_variant_entity_behavior_json(
        bp_dir / "entities" / "fbx_gem.json",
        identifier="custom:fbx_gem",
        variant_count=len(variants),
        default_variant=primary_variant,
        collision_width=0.9,
        collision_height=1.2,
        display_properties=True,
    )

    for v in variants:
        i = v["idx"]
        write_json(
            bp_dir / "items" / f"fbx_gem_item_{i}.json",
            {
                "format_version": "1.20.50",
                "minecraft:item": {
                    "description": {"identifier": f"custom:fbx_gem_item_{i}", "menu_category": {"category": "items"}},
                    "components": {
                        "minecraft:max_stack_size": 16,
                        "minecraft:icon": {"texture": f"fbx_gem_{i}"},
                        "minecraft:display_name": {"value": f"✦ {v['label']}"},
                    },
                },
            },
        )
    write_catalog_item_json(bp_dir, "fbxmesh_menu", f"fbx_gem_{primary_variant}", "FBX Mesh Gem Catalog")

    (bp_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (bp_dir / "scripts" / "main.js").write_text(
        generate_pack_script_js(
            pack_title="04_FBXMesh_Pack (FBX High-to-Low Bake)",
            pack_subtitle=f"Decimated Single-Component FBX Mesh + Baked Diffuse ({tier_desc})",
            cmd_prefix="fbxmesh",
            entity_id="custom:fbx_gem",
            item_prefix="custom:fbx_gem_item_",
            icon_prefix="textures/items/fbx_gem_",
            menu_item_id="custom:fbxmesh_menu",
            catalog_name="FBX Mesh Gem Catalog",
            variants=variants,
            include_sample_runner=False,
            enable_display_controls=True,
        ),
        encoding="utf-8",
    )

    write_mesh_display_client_assets(
        rp_dir=rp_dir,
        entity_id="custom:fbx_gem",
        prefix="fbx_gem",
        tex_prefix="fbx_gem_tex",
        geo_prefix="fbx_gem",
        variant_count=len(variants),
        primary_variant=primary_variant,
    )

    item_tex_data = {f"fbx_gem_{v['idx']}": {"textures": f"textures/items/fbx_gem_{v['idx']}"} for v in variants}
    write_json(
        rp_dir / "textures" / "item_texture.json",
        {
            "resource_pack_name": "04 FBX High-to-Low Mesh Pack RP",
            "texture_name": "atlas.items",
            "texture_data": item_tex_data,
        },
    )

    lang_lines = ["entity.custom:fbx_gem.name=FBX High-to-Low Gem"]
    for v in variants:
        lang_lines.append(f"item.custom:fbx_gem_item_{v['idx']}.name=✦ {v['label']}")
    lang_lines.append("item.custom:fbxmesh_menu.name=✦ FBX Mesh Gem Catalog")
    (rp_dir / "texts").mkdir(parents=True, exist_ok=True)
    (rp_dir / "texts" / "en_US.lang").write_text("\n".join(lang_lines) + "\n", encoding="utf-8")
    write_install_cmd(pack_dir, bp_name, rp_name, "04 FBX High-to-Low Mesh Pack")


def build_fbx_pack(
    repo_root: Path,
    source_dir: Path | None = None,
    tiers: list[dict] | None = None,
    bake_normals: bool = False,
    bake_pbr: bool = True,
    smooth_iters: int = FBX_SETTINGS["smooth_iters"],
    save_fbx: bool = False,
    fbx_out_dir: Path | None = None,
) -> list[dict]:
    t0 = time.time()
    use_pbr = bool(bake_pbr or bake_normals)
    src = source_dir if source_dir is not None else (repo_root / FBX_SETTINGS["source_dir"])
    fbx_export_dir = fbx_out_dir if fbx_out_dir is not None else (repo_root / FBX_SETTINGS["fbx_out_dir"])
    active_tiers = (
        list(tiers)
        if tiers is not None
        else resolve_tier_selection(FBX_TIERS, "", FBX_SETTINGS["default_tiers"])
    )
    fbx_files = discover_source_fbxs(src, fallback_dirs=[repo_root / "gem_files" / "FBX"])

    pack_dir = repo_root / FBX_SETTINGS["pack_dir"]
    bp_name = FBX_SETTINGS["bp_name"]
    rp_name = FBX_SETTINGS["rp_name"]
    bp_dir = pack_dir / bp_name
    rp_dir = pack_dir / rp_name

    print(
        f"\n=== Building Pack 04: 04_FBXMesh_Pack "
        f"({len(fbx_files)} FBXs x {len(active_tiers)} tier(s): {[t['key'] for t in active_tiers]}, "
        f"pbr={'on' if use_pbr else 'off'}) ==="
    )

    reset_pack_directory(
        pack_dir,
        preserve_relpaths=[f"{bp_name}/pack_icon.png", f"{rp_name}/pack_icon.png"],
    )

    single_tier = len(active_tiers) == 1
    variants: list[dict] = []
    idx = 0
    for fbx_path in fbx_files:
        display_name, slug_base = format_ply_display_name(fbx_path)
        for tier in active_tiers:
            label = display_name if single_tier else f"{display_name} [{tier['label']}]"
            variants.append(
                {
                    "idx": idx,
                    "slug": slug_base if single_tier else f"{tier['key']}_{slug_base}",
                    "label": label,
                    "fbx_path": fbx_path,
                    "tris": tier["tris"],
                    "atlas_res": tier["atlas_res"],
                    "is_primary": True if single_tier else tier["is_primary"],
                }
            )
            idx += 1

    by_fbx: dict[Path, list[dict]] = {}
    for v in variants:
        by_fbx.setdefault(v["fbx_path"], []).append(v)

    for fbx_path, fbx_variants in by_fbx.items():
        g_t0 = time.time()
        diff_path = find_matching_diffuse(fbx_path)
        hi_v, hi_f, hi_uv, hi_fuv = load_fbx_mesh(fbx_path)
        if hi_uv is None or hi_fuv is None:
            raise ValueError(f"FBX mesh is missing UV data: {fbx_path}")

        with Image.open(diff_path) as im:
            diffuse_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        hi_centroids = (
            hi_v[hi_f[:, 0]] + hi_v[hi_f[:, 1]] + hi_v[hi_f[:, 2]]
        ) * (1.0 / 3.0)
        hi_tree = cKDTree(hi_centroids, leafsize=32)
        print(
            f"  Loaded {fbx_path.name} ({len(hi_v):,} verts, {len(hi_f):,} tris) + "
            f"{diff_path.name} in {time.time() - g_t0:.2f}s"
        )

        for v in fbx_variants:
            i = v["idx"]
            vt0 = time.time()
            aux: dict = {}
            low_mesh = decimate_and_clean_fbx(
                hi_v, hi_f, target_tris=v["tris"], smooth_iters=smooth_iters
            )
            low_uv, low_fuv = unwrap_connected_charts(low_mesh, atlas_res=v["atlas_res"])
            diff_img, nrm_img = bake_high_to_low_textures(
                hi_v,
                hi_f,
                hi_uv,
                hi_fuv,
                diff_path,
                low_mesh,
                low_uv,
                low_fuv,
                atlas_res=v["atlas_res"],
                bake_normals=use_pbr,
                hi_tree=hi_tree,
                diffuse_rgb=diffuse_rgb,
                out_aux=aux,
            )

            tex_path = rp_dir / "textures" / "entity" / f"fbx_gem_tex_{i}.png"
            tex_path.parent.mkdir(parents=True, exist_ok=True)
            diff_img.save(tex_path, optimize=True)

            if use_pbr and nrm_img is not None:
                nrm_path = rp_dir / "textures" / "entity" / f"fbx_gem_tex_{i}_normal.png"
                mer_path = rp_dir / "textures" / "entity" / f"fbx_gem_tex_{i}_mer.png"
                save_rgb_png(nrm_img, nrm_path)
                mer_img = build_gem_mer_map(diff_img, aux["mask"], v["label"])
                save_rgb_png(mer_img, mer_path)
                write_texture_set_json(
                    rp_dir / "textures" / "entity" / f"fbx_gem_tex_{i}.texture_set.json",
                    color_name=f"fbx_gem_tex_{i}",
                    normal_name=f"fbx_gem_tex_{i}_normal",
                    mer_name=f"fbx_gem_tex_{i}_mer",
                )

            write_fbx_bedrock_geo(
                low_mesh,
                low_uv,
                low_fuv,
                output_geo=rp_dir / "models" / "entity" / f"fbx_gem_{i}.geo.json",
                geometry_id=f"geometry.fbx_gem_{i}",
                atlas_res=v["atlas_res"],
                target_size=FBX_SETTINGS["target_size"],
            )

            if save_fbx:
                out_stem = fbx_path.stem if single_tier else f"{fbx_path.stem}_{v['tris'] // 1000}k"
                write_binary_fbx(
                    low_mesh,
                    low_uv,
                    low_fuv,
                    diff_img,
                    fbx_export_dir / f"{out_stem}.fbx",
                    normal_img=nrm_img,
                )

            icon_img = render_fbx_icon(
                low_mesh, low_uv, low_fuv, diff_img, icon_res=FBX_SETTINGS["icon_res"]
            )
            icon_out = rp_dir / "textures" / "items" / f"fbx_gem_{i}.png"
            icon_out.parent.mkdir(parents=True, exist_ok=True)
            icon_img.save(icon_out, optimize=True)

            print(
                f"    ✓ Variant {i} ({v['label']}): {len(low_mesh.vertices):,} verts, "
                f"{len(low_mesh.faces):,} tris @ {v['atlas_res']}px in {time.time() - vt0:.2f}s"
            )

    tier_desc = ", ".join(f"{t['tris']} tris @ {t['atlas_res']}px" for t in active_tiers)
    _write_fbx_pack_manifests_and_logic(
        repo_root, pack_dir, bp_dir, rp_dir, bp_name, rp_name, variants, tier_desc, use_pbr
    )

    print(f"✓ Built 04_FBXMesh_Pack ({len(variants)} variants) in {time.time() - t0:.2f}s")
    return variants


def upgrade_existing_fbx_pack(repo_root: Path, bake_pbr: bool = True) -> list[dict]:
    """
    Upgrade an already-built `bedrock/04_FBXMesh_Pack` in-place when raw FBX scans are
    not present: inpaints `(0,0,0)` texture holes in 3D, re-unwraps positive-handedness
    Skyline OBB UVs, transfers diffuse textures via face barycentrics, generates DirectX
    normal + mineral MER PBR maps, and upgrades Bedrock renderer + display controls.
    """
    t0 = time.time()
    pack_dir = repo_root / FBX_SETTINGS["pack_dir"]
    bp_name = FBX_SETTINGS["bp_name"]
    rp_name = FBX_SETTINGS["rp_name"]
    bp_dir = pack_dir / bp_name
    rp_dir = pack_dir / rp_name

    # Read display names from en_US.lang (or fallback to main.js) before resetting disk
    labels_by_idx: dict[int, str] = {}
    lang_path = rp_dir / "texts" / "en_US.lang"
    if lang_path.exists():
        for line in lang_path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"item\.custom:fbx_gem_item_(\d+)\.name=(.+)$", line.strip())
            if m:
                labels_by_idx[int(m.group(1))] = m.group(2).lstrip("✦ ").strip()

    geo_paths = sorted(
        (rp_dir / "models" / "entity").glob("fbx_gem_*.geo.json"),
        key=lambda p: int(p.stem.split(".")[0].split("_")[-1]),
    )
    if not geo_paths:
        raise FileNotFoundError(f"No existing fbx_gem_*.geo.json found in {rp_dir / 'models' / 'entity'}")

    # Load all existing geometries and textures completely into memory first
    loaded_gems: list[dict] = []
    for gp in geo_paths:
        idx = int(gp.stem.split(".")[0].split("_")[-1])
        tex_path = rp_dir / "textures" / "entity" / f"fbx_gem_tex_{idx}.png"
        if not tex_path.exists():
            raise FileNotFoundError(f"Missing texture for variant {idx}: {tex_path}")
        geo_json = json.loads(gp.read_text(encoding="utf-8"))
        with Image.open(tex_path) as im:
            old_tex_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        label = labels_by_idx.get(idx, f"FBX Gem {idx}")
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or f"fbx_gem_{idx}"
        loaded_gems.append({
            "idx": idx,
            "label": label,
            "slug": slug,
            "geo_json": geo_json,
            "old_tex_rgb": old_tex_rgb,
        })

    print(
        f"\n=== Upgrading existing Pack 04: 04_FBXMesh_Pack "
        f"({len(loaded_gems)} gems, pbr={'on' if bake_pbr else 'off'}) ==="
    )

    reset_pack_directory(
        pack_dir,
        preserve_relpaths=[f"{bp_name}/pack_icon.png", f"{rp_name}/pack_icon.png"],
    )

    variants: list[dict] = []
    max_tris = 0
    max_res = 2048

    for item in loaded_gems:
        vt0 = time.time()
        i = item["idx"]
        label = item["label"]
        old_tex_rgb = item["old_tex_rgb"]
        old_res = int(old_tex_rgb.shape[0])
        max_res = max(max_res, old_res)

        pm = item["geo_json"]["minecraft:geometry"][0]["bones"][1]["poly_mesh"]
        pos = np.asarray(pm["positions"], dtype=np.float32)
        tris = np.asarray([[p[0][0], p[1][0], p[2][0]] for p in pm["polys"]], dtype=np.int32)
        old_uvs = np.asarray(pm["uvs"], dtype=np.float32)
        old_fuvs = np.asarray([[p[0][2], p[1][2], p[2][2]] for p in pm["polys"]], dtype=np.int32)
        max_tris = max(max_tris, len(tris))

        mesh = trimesh.Trimesh(vertices=pos, faces=tris, process=False)
        if len(mesh.faces) > 0 and float(mesh.volume) < 0.0:
            # Bedrock entity .geo.json uses left-handed X (-x); un-mirror back to right-handed space.
            pos = pos.copy()
            pos[:, 0] = -pos[:, 0]
            mesh = trimesh.Trimesh(vertices=pos, faces=tris, process=False)
        old_norms = ensure_unit_vertex_normals(mesh)

        # 1. Rasterize old UVs & repair exact-black (0,0,0) holes in 3D
        old_pys, old_pxs, old_pos, old_nrm, _, _ = rasterize_low_uv_chart(
            old_res, pos, old_norms, mesh.faces.astype(np.int32), old_uvs, old_fuvs
        )
        old_baked = old_tex_rgb[old_pys, old_pxs, :3]
        repaired_baked, n_holes = inpaint_black_holes_3d(
            old_baked, old_pys, old_pxs, old_pos, old_nrm, min_hole_px=12, atlas_res=old_res
        )
        rep_arr = np.zeros((old_res, old_res, 4), dtype=np.uint8)
        old_mask = np.zeros((old_res, old_res), dtype=bool)
        rep_arr[old_pys, old_pxs, :3] = repaired_baked
        old_mask[old_pys, old_pxs] = True
        repaired_old_rgb = np.asarray(dilate_atlas(rep_arr, old_mask).convert("RGB"), dtype=np.uint8)

        # 2. Re-unwrap with positive-handedness Skyline OBB packer & transfer via face barycentrics
        new_uv, new_fuv = unwrap_connected_charts(mesh, atlas_res=old_res)
        new_atlas, new_mask = _resample_uv_atlas_via_faces(
            old_res,
            mesh.faces.astype(np.int32),
            new_uv,
            new_fuv,
            old_uvs,
            old_fuvs,
            repaired_old_rgb,
        )
        diff_img = dilate_atlas(new_atlas, new_mask)

        tex_path = rp_dir / "textures" / "entity" / f"fbx_gem_tex_{i}.png"
        tex_path.parent.mkdir(parents=True, exist_ok=True)
        diff_img.save(tex_path, optimize=True)

        if bake_pbr:
            nrm_img = blend_micro_normals_from_diffuse(
                None, diff_img, new_mask, strength=0.22, directx_y=True
            )
            mer_img = build_gem_mer_map(diff_img, new_mask, label)
            save_rgb_png(nrm_img, rp_dir / "textures" / "entity" / f"fbx_gem_tex_{i}_normal.png")
            save_rgb_png(mer_img, rp_dir / "textures" / "entity" / f"fbx_gem_tex_{i}_mer.png")
            write_texture_set_json(
                rp_dir / "textures" / "entity" / f"fbx_gem_tex_{i}.texture_set.json",
                color_name=f"fbx_gem_tex_{i}",
                normal_name=f"fbx_gem_tex_{i}_normal",
                mer_name=f"fbx_gem_tex_{i}_mer",
            )

        write_fbx_bedrock_geo(
            mesh,
            new_uv,
            new_fuv,
            output_geo=rp_dir / "models" / "entity" / f"fbx_gem_{i}.geo.json",
            geometry_id=f"geometry.fbx_gem_{i}",
            atlas_res=old_res,
            target_size=FBX_SETTINGS["target_size"],
        )

        icon_img = render_fbx_icon(mesh, new_uv, new_fuv, diff_img, icon_res=FBX_SETTINGS["icon_res"])
        icon_out = rp_dir / "textures" / "items" / f"fbx_gem_{i}.png"
        icon_out.parent.mkdir(parents=True, exist_ok=True)
        icon_img.save(icon_out, optimize=True)

        variants.append({
            "idx": i,
            "slug": item["slug"],
            "label": label,
            "tris": len(mesh.faces),
            "atlas_res": old_res,
            "is_primary": True,
        })
        print(
            f"    ✓ Upgraded Variant {i} ({label}): {len(mesh.faces):,} tris @ {old_res}px, "
            f"inpainted {n_holes:,} hole px in {time.time() - vt0:.2f}s"
        )

    tier_desc = f"{max_tris} tris @ {max_res}px"
    _write_fbx_pack_manifests_and_logic(
        repo_root, pack_dir, bp_dir, rp_dir, bp_name, rp_name, variants, tier_desc, bake_pbr
    )
    print(f"✓ Upgraded 04_FBXMesh_Pack ({len(variants)} variants) in {time.time() - t0:.2f}s")
    return variants


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Pack 04: 04_FBXMesh_Pack from gem_files/FBX/*.fbx")
    parser.add_argument("--source-dir", type=Path, default=None, help="Directory containing .fbx files (default: gem_files/FBX_Source/)")
    parser.add_argument("--tiers", type=str, default=None, help="Comma-separated tiers: low, med, high, or all")
    parser.add_argument("--bake-normals", action="store_true", help="Compatible alias (PBR normals+MER enabled by default)")
    parser.add_argument("--no-pbr", action="store_true", help="Disable PBR normal & MER map baking")
    parser.add_argument("--upgrade-existing", action="store_true", help="Upgrade existing built Pack 04 in-place without raw FBXs")
    parser.add_argument("--smooth-iters", type=int, default=FBX_SETTINGS["smooth_iters"], help="Taubin smoothing iterations (default: 1)")
    parser.add_argument("--save-fbx", action="store_true", help="Also save reduced .fbx + _diffuse.png to gem_files/FBX_Reduced/")
    parser.add_argument("--fbx-out-dir", type=Path, default=None, help="Output folder for --save-fbx (default: gem_files/FBX_Reduced/)")
    parser.add_argument("-y", "--yes", action="store_true", help="Non-interactive mode (use default tier: med)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if args.upgrade_existing:
        upgrade_existing_fbx_pack(repo_root, bake_pbr=not args.no_pbr)
        return

    save_fbx = args.save_fbx
    if args.tiers is not None:
        selected_tiers = resolve_tier_selection(FBX_TIERS, args.tiers, FBX_SETTINGS["default_tiers"])
    elif args.yes:
        selected_tiers = resolve_tier_selection(FBX_TIERS, "", FBX_SETTINGS["default_tiers"])
    else:
        selected_tiers = prompt_quality_tiers("04_FBXMesh_Pack", FBX_TIERS, FBX_SETTINGS["default_tiers"])
        if not save_fbx:
            try:
                ans = input("Save reduced .fbx + _diffuse.png copies to gem_files/FBX_Reduced/? [y/N]: ").strip().lower()
            except EOFError:
                ans = ""
            save_fbx = ans in ("y", "yes")

    build_fbx_pack(
        repo_root,
        source_dir=args.source_dir,
        tiers=selected_tiers,
        bake_normals=args.bake_normals,
        bake_pbr=not args.no_pbr,
        smooth_iters=args.smooth_iters,
        save_fbx=save_fbx,
        fbx_out_dir=args.fbx_out_dir,
    )


if __name__ == "__main__":
    main()
