#!/usr/bin/env python3
"""tint.py COLOUR OUT : the style in another colour (#rrggbb): style-night/ copied to OUT with its teal turned. Nothing to compile.

Works in OKLCH: only the hue turns, and how strong the colour is follows COLOUR. Lightness stays, so text stays as readable as before.
Only the theme's own green-to-blue tones move; coral (close, a full disk) and gold stay. Needs python-numpy and python-pillow."""
import io, pathlib, re, shutil, sys
import numpy as np

REF = "349ca8"           # the theme's own accent
HUES = (140, 262)        # OKLCH hues that belong to the theme (sage green .. sea blue)

M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])
M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])
I1, I2 = np.linalg.inv(M1), np.linalg.inv(M2)


def to_lab(rgb):
    x = np.asarray(rgb, float) / 255
    x = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
    return np.cbrt(x @ M1.T) @ M2.T


def to_linear(lab):
    return ((lab @ I2.T) ** 3) @ I1.T


def lch(rgb):
    lab = to_lab(rgb)
    return lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360


def six(text):
    return [int(text[i:i + 2], 16) for i in (0, 2, 4)]


class Turn:
    def __init__(self, colour):
        _, c0, h0 = lch(six(REF)); _, c1, h1 = lch(six(colour))
        self.by = h1 - h0
        self.gain = float(np.clip(c1 / c0, 0, 1.45))

    def __call__(self, rgb):
        rgb = np.asarray(rgb, float)
        l, c, h = lch(rgb)
        hit = (h >= HUES[0]) & (h <= HUES[1]) & (c > .0015)
        angle = np.radians(h + self.by); want = c * self.gain

        def lin(k):
            return to_linear(np.stack([l, want * k * np.cos(angle), want * k * np.sin(angle)], -1))
        # too vivid for the screen at this lightness: less colour, same lightness
        low, high = np.zeros_like(want), np.ones_like(want)
        full = lin(high); fits = ((full >= -1e-4) & (full <= 1 + 1e-4)).all(-1)
        for _ in range(12):
            mid = (low + high) / 2; x = lin(mid); ok = ((x >= -1e-4) & (x <= 1 + 1e-4)).all(-1)
            low, high = np.where(ok, mid, low), np.where(ok, high, mid)
        x = np.clip(lin(np.where(fits, 1, low)), 0, 1)
        x = np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055) * 255
        return np.where(hit[..., None], x, rgb).round().clip(0, 255).astype(int)


def png(data, turn):
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGBA"); a = np.array(im)
    # few distinct colours compared with pixels: turn each once
    flat, back = np.unique(a[..., :3].reshape(-1, 3), axis=0, return_inverse=True)
    a[..., :3] = turn(flat)[back.reshape(-1)].reshape(a[..., :3].shape)
    out = io.BytesIO(); Image.fromarray(a).save(out, "PNG"); return out.getvalue()


def text(s, turn):
    def hexa(m):
        alpha, body = (m[1][:2], m[1][2:]) if len(m[1]) == 8 else ("", m[1])
        return "#" + alpha + "%02x%02x%02x" % tuple(turn(six(body)))
    s = re.sub(r"#([0-9a-fA-F]{8}|[0-9a-fA-F]{6})(?![0-9a-zA-Z])", hexa, s)
    return re.sub(r"(rgba?\()\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", lambda m: m[1] + ", ".join(map(str, turn([int(m[2]), int(m[3]), int(m[4])]))), s)


def main(colour, out):
    turn = Turn(colour); out = pathlib.Path(out); new = out.with_name(out.name + ".new")
    shutil.rmtree(new, ignore_errors=True); shutil.copytree(pathlib.Path(__file__).resolve().parent / "style-night", new)
    for f in new.rglob("*"):
        if f.suffix == ".png":
            f.write_bytes(png(f.read_bytes(), turn))
        elif f.suffix in (".css", ".svg", ".ini"):
            f.write_text(text(f.read_text(), turn))
    shutil.rmtree(out, ignore_errors=True); new.rename(out)


if __name__ == "__main__":
    if len(sys.argv) != 3 or not re.fullmatch(r"#?[0-9a-fA-F]{6}", sys.argv[1]):
        sys.exit(__doc__)
    main(sys.argv[1].lstrip("#").lower(), sys.argv[2])
