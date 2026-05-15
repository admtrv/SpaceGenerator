"""
Generates a single-image OpenGL cubemap skybox in horizontal cross layout:

     [+Y]
[-X] [+Z] [+X] [-Z]
     [-Y]

Output: 
    one PNG only.

Requirements:
    pip install pillow numpy
"""

from PIL import Image
import numpy as np
import math
import argparse
import os


FACE_NAMES = ["posx", "negx", "posy", "negy", "posz", "negz"]


def project_to_face(d, face):
    x, y, z = d
    ax, ay, az = abs(x), abs(y), abs(z)

    if face == "posx":
        if x <= 0:
            return None
        return -z / ax, -y / ax

    if face == "negx":
        if x >= 0:
            return None
        return z / ax, -y / ax

    if face == "posy":
        if y <= 0:
            return None
        return x / ay, z / ay

    if face == "negy":
        if y >= 0:
            return None
        return x / ay, -z / ay

    if face == "posz":
        if z <= 0:
            return None
        return x / az, -y / az

    if face == "negz":
        if z >= 0:
            return None
        return -x / az, -y / az

    return None


def alpha_blend_patch(face_img, face_size, cx, cy, radius, color, rays=False, rays_scale=1.0):
    pad = max(2, int(math.ceil(radius * (5.5 if rays else 3.5))))
    x0 = int(math.floor(cx - pad))
    y0 = int(math.floor(cy - pad))
    x1 = int(math.ceil(cx + pad + 1))
    y1 = int(math.ceil(cy + pad + 1))

    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(face_size, x1), min(face_size, y1)

    if ix0 >= ix1 or iy0 >= iy1:
        return

    xs = np.arange(ix0, ix1, dtype=np.float32) - cx
    ys = np.arange(iy0, iy1, dtype=np.float32) - cy
    xx, yy = np.meshgrid(xs, ys)
    dist2 = xx * xx + yy * yy

    sigma = max(0.40, radius * 0.70)
    alpha = np.exp(-dist2 / (2.0 * sigma * sigma))

    if rays:
        line_w = max(0.40, radius * 0.14)
        falloff = max(1.0, radius * 3.2)

        h = np.exp(-(yy * yy) / (2 * line_w * line_w)) * np.exp(-(np.abs(xx)) / falloff)
        v = np.exp(-(xx * xx) / (2 * line_w * line_w)) * np.exp(-(np.abs(yy)) / falloff)
        d1 = np.exp(-((yy - xx) ** 2) / (2 * (line_w * 1.5) ** 2)) * np.exp(-(np.sqrt(dist2)) / max(1.0, radius * 2.2))
        d2 = np.exp(-((yy + xx) ** 2) / (2 * (line_w * 1.5) ** 2)) * np.exp(-(np.sqrt(dist2)) / max(1.0, radius * 2.2))

        alpha = np.maximum(alpha, rays_scale * 0.70 * h)
        alpha = np.maximum(alpha, rays_scale * 0.70 * v)
        alpha = np.maximum(alpha, rays_scale * 0.24 * d1)
        alpha = np.maximum(alpha, rays_scale * 0.24 * d2)

    alpha = np.clip(alpha, 0, 1)
    alpha_u8 = (alpha * color[3]).astype(np.uint8)

    patch = np.zeros((iy1 - iy0, ix1 - ix0, 4), dtype=np.uint8)
    patch[..., 0] = color[0]
    patch[..., 1] = color[1]
    patch[..., 2] = color[2]
    patch[..., 3] = alpha_u8

    face_img.alpha_composite(Image.fromarray(patch, "RGBA"), (ix0, iy0))


def make_rotation_matrix(ax_deg=27.0, ay_deg=-18.0, az_deg=43.0):
    ax = math.radians(ax_deg)
    ay = math.radians(ay_deg)
    az = math.radians(az_deg)

    Rx = np.array([
        [1, 0, 0],
        [0, math.cos(ax), -math.sin(ax)],
        [0, math.sin(ax),  math.cos(ax)]
    ], dtype=float)

    Ry = np.array([
        [ math.cos(ay), 0, math.sin(ay)],
        [0,             1, 0],
        [-math.sin(ay), 0, math.cos(ay)]
    ], dtype=float)

    Rz = np.array([
        [math.cos(az), -math.sin(az), 0],
        [math.sin(az),  math.cos(az), 0],
        [0,             0,            1]
    ], dtype=float)

    return Rz @ Ry @ Rx


def random_unit_vector(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def random_band_vector(rng, band_sigma, rot):
    theta = rng.uniform(0, 2 * math.pi)
    z = np.clip(rng.normal(0.0, band_sigma), -0.85, 0.85)
    r = math.sqrt(max(0.0, 1.0 - z * z))
    v = np.array([r * math.cos(theta), z, r * math.sin(theta)], dtype=float)
    return rot @ v


def star_style(rng, args):
    p = rng.random()

    # faint
    if p < args.faint_ratio:
        alpha = int(rng.integers(args.faint_alpha_min, args.faint_alpha_max + 1))
        radius = rng.uniform(args.faint_size_min, args.faint_size_max)
        rays = False

    # medium
    elif p < args.faint_ratio + args.medium_ratio:
        alpha = int(rng.integers(args.medium_alpha_min, args.medium_alpha_max + 1))
        radius = rng.uniform(args.medium_size_min, args.medium_size_max)
        rays = rng.random() < args.medium_rays_prob

    # bright
    elif p < args.faint_ratio + args.medium_ratio + args.bright_ratio:
        alpha = int(rng.integers(args.bright_alpha_min, args.bright_alpha_max + 1))
        radius = rng.uniform(args.bright_size_min, args.bright_size_max)
        rays = rng.random() < args.bright_rays_prob

    # giant
    else:
        alpha = int(rng.integers(args.giant_alpha_min, args.giant_alpha_max + 1))
        radius = rng.uniform(args.giant_size_min, args.giant_size_max)
        rays = True

    radius *= args.star_size_scale
    alpha = max(0, min(255, int(alpha * args.alpha_scale)))

    tint = rng.random()
    if tint < 0.52:
        rgb = np.array([255, 255, 255], dtype=float)
    elif tint < 0.72:
        rgb = np.array([255, rng.integers(235, 256), rng.integers(205, 241)], dtype=float)
    elif tint < 0.91:
        rgb = np.array([rng.integers(190, 236), rng.integers(220, 251), 255], dtype=float)
    else:
        rgb = np.array([255, rng.integers(195, 231), rng.integers(165, 211)], dtype=float)

    rgb *= args.brightness_scale
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    return (int(rgb[0]), int(rgb[1]), int(rgb[2]), alpha), radius, rays


def render_directional_point(d, color, radius, rays, faces, face_size, rays_scale):
    d = d / np.linalg.norm(d)
    margin = (radius * 7.0) / face_size * 2.0

    for face_name, img in faces.items():
        proj = project_to_face(d, face_name)
        if proj is None:
            continue

        s, t = proj
        if -1.0 - margin <= s <= 1.0 + margin and -1.0 - margin <= t <= 1.0 + margin:
            px = (s + 1.0) * 0.5 * (face_size - 1)
            py = (t + 1.0) * 0.5 * (face_size - 1)
            alpha_blend_patch(img, face_size, px, py, radius, color, rays=rays, rays_scale=rays_scale)


def build_cross_image(faces, face_size):
    cross = Image.new("RGB", (face_size * 4, face_size * 3), (0, 0, 0))
    layout = {
        "posy": (1, 0),
        "negx": (0, 1),
        "posz": (1, 1),
        "posx": (2, 1),
        "negz": (3, 1),
        "negy": (1, 2),
    }

    for name, (cx, cy) in layout.items():
        cross.paste(faces[name].convert("RGB"), (cx * face_size, cy * face_size))

    return cross


def parse_args():
    p = argparse.ArgumentParser(description="Generate a single-image space skybox in 4x3 horizontal cross layout.")

    p.add_argument("--output", default="space_skybox_cross.png", help="Output PNG path")
    p.add_argument("--face-size", type=int, default=1024, help="Size of one cubemap face")
    p.add_argument("--seed", type=int, default=20260511)

    # counts
    p.add_argument("--stars", type=int, default=18000, help="Main star count")
    p.add_argument("--dust", type=int, default=6000, help="Extra tiny star/dust count")
    p.add_argument("--haze", type=int, default=600, help="Soft haze blob count")

    # distribution
    p.add_argument("--band-prob", type=float, default=0.45, help="Chance a star is sampled from the galaxy band")
    p.add_argument("--band-sigma", type=float, default=0.16, help="Galaxy band thickness")
    p.add_argument("--rot-x", type=float, default=27.0)
    p.add_argument("--rot-y", type=float, default=-18.0)
    p.add_argument("--rot-z", type=float, default=43.0)

    # global visual scaling
    p.add_argument("--star-size-scale", type=float, default=1.0, help="Global scale for all main star sizes")
    p.add_argument("--alpha-scale", type=float, default=1.0, help="Global alpha multiplier for main stars")
    p.add_argument("--brightness-scale", type=float, default=1.0, help="Global RGB brightness multiplier")
    p.add_argument("--rays-scale", type=float, default=1.0, help="Strength of star spikes")

    # ratios of star classes
    p.add_argument("--faint-ratio", type=float, default=0.72)
    p.add_argument("--medium-ratio", type=float, default=0.22)
    p.add_argument("--bright-ratio", type=float, default=0.05)
    p.add_argument("--giant-ratio", type=float, default=0.01)

    # faint stars
    p.add_argument("--faint-size-min", type=float, default=0.45)
    p.add_argument("--faint-size-max", type=float, default=0.95)
    p.add_argument("--faint-alpha-min", type=int, default=110)
    p.add_argument("--faint-alpha-max", type=int, default=190)

    # medium stars
    p.add_argument("--medium-size-min", type=float, default=0.90)
    p.add_argument("--medium-size-max", type=float, default=1.70)
    p.add_argument("--medium-alpha-min", type=int, default=150)
    p.add_argument("--medium-alpha-max", type=int, default=220)
    p.add_argument("--medium-rays-prob", type=float, default=0.10)

    # bright stars
    p.add_argument("--bright-size-min", type=float, default=1.60)
    p.add_argument("--bright-size-max", type=float, default=2.80)
    p.add_argument("--bright-alpha-min", type=int, default=185)
    p.add_argument("--bright-alpha-max", type=int, default=240)
    p.add_argument("--bright-rays-prob", type=float, default=0.45)

    # giant stars
    p.add_argument("--giant-size-min", type=float, default=2.60)
    p.add_argument("--giant-size-max", type=float, default=4.20)
    p.add_argument("--giant-alpha-min", type=int, default=235)
    p.add_argument("--giant-alpha-max", type=int, default=255)

    # dust
    p.add_argument("--dust-size-min", type=float, default=0.22)
    p.add_argument("--dust-size-max", type=float, default=0.48)
    p.add_argument("--dust-alpha-min", type=int, default=40)
    p.add_argument("--dust-alpha-max", type=int, default=95)
    p.add_argument("--dust-brightness", type=float, default=1.0)

    # haze
    p.add_argument("--haze-size-min", type=float, default=2.0)
    p.add_argument("--haze-size-max", type=float, default=5.5)
    p.add_argument("--haze-alpha-min", type=int, default=4)
    p.add_argument("--haze-alpha-max", type=int, default=12)
    p.add_argument("--haze-brightness", type=float, default=1.0)

    return p.parse_args()


def main():
    args = parse_args()

    total_ratio = args.faint_ratio + args.medium_ratio + args.bright_ratio + args.giant_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("faint/medium/bright/giant ratios must sum to 1.0")

    rng = np.random.default_rng(args.seed)
    face_size = args.face_size
    rot = make_rotation_matrix(args.rot_x, args.rot_y, args.rot_z)

    faces = {
        name: Image.new("RGBA", (face_size, face_size), (0, 0, 0, 255))
        for name in FACE_NAMES
    }

    # main stars
    for _ in range(args.stars):
        d = random_band_vector(rng, args.band_sigma, rot) if rng.random() < args.band_prob else random_unit_vector(rng)
        color, radius, rays = star_style(rng, args)
        render_directional_point(d, color, radius, rays, faces, face_size, args.rays_scale)

    # tiny dust / extra stars
    for _ in range(args.dust):
        d = random_band_vector(rng, args.band_sigma, rot) if rng.random() < min(1.0, args.band_prob + 0.15) else random_unit_vector(rng)
        alpha = int(rng.integers(args.dust_alpha_min, args.dust_alpha_max + 1))
        alpha = max(0, min(255, int(alpha * args.alpha_scale)))
        radius = rng.uniform(args.dust_size_min, args.dust_size_max) * args.star_size_scale

        base = np.array([200, 210, 240], dtype=float) * args.dust_brightness * args.brightness_scale
        base = np.clip(base, 0, 255).astype(np.uint8)
        color = (int(base[0]), int(base[1]), int(base[2]), alpha)

        render_directional_point(d, color, radius, False, faces, face_size, args.rays_scale)

    # haze / faint nebulous glow
    for _ in range(args.haze):
        d = random_band_vector(rng, args.band_sigma, rot)
        alpha = int(rng.integers(args.haze_alpha_min, args.haze_alpha_max + 1))
        radius = rng.uniform(args.haze_size_min, args.haze_size_max) * args.star_size_scale

        base = np.array([45, 55, 80], dtype=float) * args.haze_brightness
        base = np.clip(base, 0, 255).astype(np.uint8)
        color = (int(base[0]), int(base[1]), int(base[2]), alpha)

        render_directional_point(d, color, radius, False, faces, face_size, args.rays_scale)

    result = build_cross_image(faces, face_size)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    result.save(args.output, optimize=True)
    print(f"Saved: {args.output}")
    print(f"Resolution: {result.size[0]}x{result.size[1]}")


if __name__ == "__main__":
    main()
