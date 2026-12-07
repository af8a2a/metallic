#!/usr/bin/env python3
"""
Generate a realistic high-density Unreal Groom-style binary strand asset (12,000+ strands,
180,000+ segments) draped naturally from a sculpted scalp crown & center part into cascading
multi-clump wavy locks, validating Metallic's GPU 16x16 tiled visibility, 512x512 Deep Opacity
Map (DOM) self-shadowing, and Dual-Scattering Chiang hair rendering pipeline.
"""

from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "Asset" / "Strands"
MAGIC = 0x4D52474D  # "MGRM"
VERSION = 1


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


def build_realtime_groom() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261206)

    num_clumps = 64
    strands_per_clump = 192  # 64 * 192 = 12,288 strands
    points_per_strand = 16   # 15 segments per strand -> 184,320 smooth segments!

    # Sculpted ellipsoidal head/scalp dome centered at (0, 0.24, 0)
    head_cy = 0.24
    head_rx, head_ry, head_rz = 0.34, 0.38, 0.36

    # Generate guide clumps distributed across an anatomically accurate scalp cap:
    # higher forehead hairline in front (+Z), sweeping down at temples (+/-X) and nape (-Z).
    clumps = []
    for ci in range(num_clumps):
        frac = (ci + 0.5) / num_clumps
        theta = ci * 2.399963229728653  # golden angle
        st = math.sin(theta)  # +1 = front forehead (+Z), -1 = back nape (-Z)
        # Anatomical hairline elevation angle phi_max(theta) from crown top (+Y)
        front_factor = max(0.0, st)
        back_factor = max(0.0, -st)
        phi_max = 1.14 - 0.30 * (front_factor ** 1.4) + 0.32 * (back_factor ** 1.2)
        phi = 0.04 + (phi_max - 0.04) * math.sqrt(frac)

        # Root point on scalp ellipsoid
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        rx = head_rx * sin_p * math.cos(theta)
        ry = head_cy + head_ry * cos_p
        rz = head_rz * sin_p * math.sin(theta)

        # Keep front face window naturally parted while keeping lush crown coverage over upper forehead
        side = 1.0 if rx >= 0.0 else -1.0
        part_push = 0.036 * side * math.exp(-(rx / 0.14) ** 2) * (front_factor * smoothstep(0.28, 0.80, phi))
        rx += part_push

        # Guide wave & curl parameters per clump
        wave_freq = rng.uniform(2.2, 3.2)
        wave_phase = theta * 1.4 + phi * 2.1 + rng.uniform(-0.35, 0.35)
        wave_amp = rng.uniform(0.038, 0.068)
        length = rng.uniform(0.95, 1.20) - 0.10 * front_factor
        clumps.append((rx, ry, rz, side, theta, phi, wave_freq, wave_phase, wave_amp, length))

    records_bytes = bytearray()
    points_bytes = bytearray()
    strand_id = 10000
    point_cursor = 0

    for ci, (cx, cy, cz, side, theta, phi, wfreq, wphase, wamp, clen) in enumerate(clumps):
        # Tangent frame on scalp at clump root for child strand distribution
        radial_x = cx / head_rx
        radial_y = (cy - head_cy) / head_ry
        radial_z = cz / head_rz
        rlen = math.sqrt(radial_x * radial_x + radial_y * radial_y + radial_z * radial_z)
        snx, sny, snz = radial_x / rlen, radial_y / rlen, radial_z / rlen

        # Outward horizontal flow direction away from crown center-part
        out_x = math.cos(theta) * 0.72 + side * 0.45
        out_z = math.sin(theta) * 0.85
        olen = math.hypot(out_x, out_z)
        out_x, out_z = (out_x / olen, out_z / olen) if olen > 1e-6 else (side, 0.0)

        for si in range(strands_per_clump):
            r_disc = math.sqrt(rng.random()) * 0.048
            a_disc = rng.uniform(0.0, 2.0 * math.pi)
            ox = math.cos(a_disc) * r_disc
            oz = math.sin(a_disc) * r_disc

            # 5% delicate flyaway stray hairs for soft organic silhouette
            is_flyaway = rng.random() < 0.05
            fly_scale = rng.uniform(1.6, 2.8) if is_flyaway else 1.0
            frizz_freq = rng.uniform(8.0, 15.0)
            frizz_phase = rng.uniform(0.0, 6.283185)
            frizz_amp = rng.uniform(0.003, 0.010) * fly_scale
            strand_len = clen * rng.uniform(0.88, 1.06)

            root_r = rng.uniform(0.0011, 0.0017)
            tip_r = root_r * 0.25
            opacity = rng.uniform(0.76, 0.94) if not is_flyaway else rng.uniform(0.42, 0.68)

            # Outward-facing stable strand normal
            nx, ny, nz = snx, max(sny * 0.35, 0.1), snz + 0.35
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

            records_bytes.extend(
                struct.pack(
                    "<IIffffII",
                    strand_id,
                    0,  # material 0
                    opacity,
                    nx,
                    ny,
                    nz,
                    point_cursor,
                    points_per_strand,
                )
            )
            strand_id += 1
            point_cursor += points_per_strand

            # Start each child strand cleanly rooted on the scalp ellipsoid
            start_x = cx + ox * 0.85
            start_z = cz + oz * 0.85
            h_rad_sq = (start_x / head_rx) ** 2 + (start_z / head_rz) ** 2
            start_y = head_cy + head_ry * math.sqrt(max(0.02, 1.0 - min(h_rad_sq, 0.98)))

            for pi in range(points_per_strand):
                t = pi / (points_per_strand - 1)
                # Smooth crown arch -> draped cascade around head ellipsoid -> flowing S-wave tips
                arch_lift = 0.065 * math.sin(min(t * 2.6, 1.0) * math.pi) * (1.0 - t)
                lateral_flow = (0.28 * (1.0 - math.exp(-3.2 * t)) + 0.16 * (t ** 1.4))
                wave = wamp * math.sin(t * wfreq * math.pi + wphase) * (t ** 1.15)
                wave_z = wamp * 0.72 * math.cos(t * wfreq * math.pi * 0.9 + wphase) * (t ** 1.15)

                gx = start_x + out_x * lateral_flow + wave * side
                gy = start_y + arch_lift - strand_len * (t ** 1.12)
                gz = start_z + out_z * lateral_flow + wave_z

                # Push strand gently outside inner head collision ellipsoid so hair wraps around crown naturally!
                dx_h = gx / (head_rx + 0.025)
                dy_h = (gy - head_cy) / (head_ry + 0.025)
                dz_h = gz / (head_rz + 0.025)
                d_ell = math.sqrt(dx_h * dx_h + dy_h * dy_h + dz_h * dz_h)
                if d_ell < 1.0 and gy > head_cy - 0.36:
                    push = 1.0 / max(d_ell, 1e-4)
                    gx = dx_h * push * (head_rx + 0.025)
                    gy = head_cy + dy_h * push * (head_ry + 0.025)
                    gz = dz_h * push * (head_rz + 0.025)

                # Keep front face corridor clear below hairline so parted waves frame forehead & cheekbones cleanly
                if gz > 0.12 and -0.22 < gy < 0.36:
                    face_r = 0.215 if gy > 0.02 else 0.175
                    if abs(gx) < face_r:
                        gx = side * (face_r + (face_r - abs(gx)) * 0.20)

                # Neck & shoulder drape collision so hair rests naturally over/behind the sculpted bust
                if gy < -0.14:
                    # Neck ellipsoid around (0, -0.30, -0.04)
                    dnx = gx / 0.185
                    dnz = (gz + 0.04) / 0.195
                    d_neck = math.hypot(dnx, dnz)
                    if gy > -0.44 and d_neck < 1.0:
                        np = 1.0 / max(d_neck, 1e-4)
                        gx = dnx * np * 0.185
                        gz = -0.04 + dnz * np * 0.195
                    # Shoulder/bust torso ellipsoid around (0, -0.60, -0.02)
                    dsx = gx / 0.635
                    dsy = (gy + 0.60) / 0.245
                    dsz = (gz + 0.02) / 0.305
                    d_sh = math.sqrt(dsx * dsx + dsy * dsy + dsz * dsz)
                    if d_sh < 1.0:
                        sp = 1.0 / max(d_sh, 1e-4)
                        gx = dsx * sp * 0.635
                        gy = -0.60 + dsy * sp * 0.245
                        gz = -0.02 + dsz * sp * 0.305

                # Clump attraction + subtle helical lock twist & frizz
                clump_pull = 1.0 - 0.62 * math.sin(min(t * 1.15, 1.0) * math.pi * 0.80)
                twist_ang = a_disc + t * 2.4
                tx_off = (math.cos(twist_ang) * r_disc * clump_pull - ox * 0.85) * min(t * 3.0, 1.0) * fly_scale
                tz_off = (math.sin(twist_ang) * r_disc * clump_pull - oz * 0.85) * min(t * 3.0, 1.0) * fly_scale
                fx = math.sin(t * frizz_freq + frizz_phase) * frizz_amp * t
                fz = math.cos(t * frizz_freq * 1.13 + frizz_phase) * frizz_amp * t

                px = gx + tx_off + fx
                py = gy
                pz = gz + tz_off + fz
                rad = root_r * (1.0 - t) + tip_r * t
                points_bytes.extend(struct.pack("<ffff", px, py, pz, rad))

    strand_count = num_clumps * strands_per_clump
    point_count = strand_count * points_per_strand
    header = struct.pack("<IIII", MAGIC, VERSION, strand_count, point_count)

    bin_path = OUT_DIR / "RealtimeGroom.strands.bin"
    bin_path.write_bytes(header + bytes(records_bytes) + bytes(points_bytes))

    json_path = OUT_DIR / "RealtimeGroom.strands.json"
    json_path.write_text(
        json.dumps(
            {
                "version": 1,
                "materialRoot": "..",
                "materials": ["asset://Materials/Examples/ChestnutFiber.material"],
                "binaryData": "RealtimeGroom.strands.bin",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {strand_count:,} strands ({strand_count * (points_per_strand - 1):,} segments) -> "
        f"{bin_path} ({bin_path.stat().st_size / (1024 * 1024):.2f} MiB)"
    )


if __name__ == "__main__":
    build_realtime_groom()
