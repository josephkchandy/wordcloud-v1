# make_portrait_wordcloud_v2.py
# ------------------------------------------------------------
# Portrait-like word cloud from:
#   - mask.png  (your photo; light/grey = drawable)
#   - word_frequencies.csv (word,score | word,count)
# Goals:
#   - Follow the photo's shading
#   - Keep big words MUCH smaller (compression + caps)
#   - Dense fill with smooth detail
# Output: portrait_wordcloud.png (transparent)
# ------------------------------------------------------------

import os, csv, re, unicodedata
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageOps, ImageFilter
from wordcloud import WordCloud, ImageColorGenerator

# ---------- inputs / outputs ----------
MASK_PATH = "mask.png"
FREQS_CSV = "word_frequencies.csv"
OUT_PNG   = "portrait_wordcloud.png"

# Pick a TrueType font on your PC:
FONT_PATHS = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
]
FONT_PATH = next((p for p in FONT_PATHS if os.path.exists(p)), None)
if FONT_PATH is None:
    raise SystemExit("Set FONT_PATH to a .ttf that exists (e.g. C:\\Windows\\Fonts\\arial.ttf).")

# ---------- size control for huge words ----------
SIZE_COMPRESS_POW = 0.38   # <1 shrinks big words a lot (try 0.35–0.6)
TOP_CAP           = 0.18   # hard cap on any single word weight (0.12–0.22)
DROP_TOP_N        = 0      # optionally drop the top N words entirely (0 keeps all)

# ---------- layout controls ----------
MIN_SIDE    = 1800
MAX_FONT    = 140          # hard ceiling for font size (shrink "giants")
MIN_FONT    = 3
REL_SCALE_BIG  = 0.30
REL_SCALE_MID  = 0.24
REL_SCALE_TINY = 0.18

# ---------- mask shaping ----------
SHADOW_LIFT  = 0.62        # raise for more fill in dark areas (0.55–0.7)
GAMMA        = 1.10        # mild contrast
SMOOTH_BLUR  = 2           # mask smoothing

# ---------- helpers ----------
def load_freqs(csv_path):
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        rows = [r for r in csv.reader(f) if r]
    if not rows: raise SystemExit("Empty CSV.")
    header = [s.strip().lower() for s in rows[0]]
    if ("word" in header and ("score" in header or "count" in header)) or \
       ("term" in header and ("score" in header or "count" in header)):
        rows = rows[1:]
    freqs = OrderedDict()
    for r in rows:
        if len(r)<2: continue
        w = unicodedata.normalize("NFC", r[0]).strip()
        # keep only words (no single initials)
        if not re.fullmatch(r"[A-Za-z]{2,}", w): continue
        try: v = float(r[1])
        except: continue
        freqs[w] = freqs.get(w, 0.0) + v
    if not freqs: raise SystemExit("No usable words after filtering.")
    # compress extremes
    vals = np.array(list(freqs.values()), dtype=float)
    vals = vals / (vals.max() if vals.max()>0 else 1.0)
    vals = np.power(vals, SIZE_COMPRESS_POW)              # squash giants
    vals = np.clip(vals, 0, TOP_CAP)                      # cap max
    # optional: drop top N by rank (after compression)
    if DROP_TOP_N > 0:
        order = np.argsort(vals)[::-1]
        for idx in order[:DROP_TOP_N]:
            key = list(freqs.keys())[idx]
            vals[idx] = 0.0
    # renormalize to 0..1 (avoid all zeros)
    if vals.max() == 0:
        vals = np.ones_like(vals) * 0.01
    else:
        vals = vals / vals.max()
    out = OrderedDict((k, float(v)) for k, v in zip(freqs.keys(), vals))
    return out

def brightness_mask(photo):
    w, h = photo.size
    gray = ImageOps.grayscale(photo)
    gray = gray.filter(ImageFilter.GaussianBlur(1))
    arr = np.asarray(gray, np.float32) / 255.0
    arr = np.power(arr, GAMMA)
    arr = (arr - arr.min()) / (arr.max()-arr.min() + 1e-8)
    # auto-invert so faces are bright
    border = np.hstack([arr[:, :int(0.08*w)], arr[:, int(0.92*w):]])
    center = arr[int(0.25*h):int(0.75*h), int(0.25*w):int(0.75*w)]
    if border.mean() > center.mean():
        arr = 1.0 - arr
    # lift shadows so hair/eyes aren’t pure “no-draw”
    arr = np.clip(arr*(1-SHADOW_LIFT) + SHADOW_LIFT, 0, 1)
    if SMOOTH_BLUR>0:
        arr = cv2_gauss(arr, SMOOTH_BLUR)
    return arr  # float 0..1

def cv2_gauss(a, sigma):
    # PIL Gaussian for floats is limited; implement with OpenCV if present; else fallback
    try:
        import cv2
        return cv2.GaussianBlur(a, (0,0), sigma)
    except Exception:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(a, sigma)

def render_layer(freqs, mask_f, lo, hi, rel_scaling, max_words, min_font, max_font, font_path, color_img):
    band = mask_f.copy()
    band[band < lo] = 0.0
    band[band > hi] = hi
    if hi>lo:
        band = (band - lo) / (hi - lo)
    band = np.clip(band, 0, 1)
    mask_u8 = (band * 255).astype(np.uint8)

    wc = WordCloud(
        width=mask_u8.shape[1],
        height=mask_u8.shape[0],
        background_color=None, mode="RGBA",
        mask=mask_u8,
        font_path=font_path,
        max_words=min(max_words, len(freqs)),
        min_font_size=min_font,
        max_font_size=max_font,
        prefer_horizontal=0.9,
        relative_scaling=rel_scaling,
        collocations=False,
        margin=0,
        random_state=42,
    ).generate_from_frequencies(freqs)

    wc = wc.recolor(color_func=ImageColorGenerator(color_img))
    return wc.to_image()

# ---------- main ----------
def main():
    if not os.path.exists(MASK_PATH): raise SystemExit("mask.png not found")
    if not os.path.exists(FREQS_CSV): raise SystemExit("word_frequencies.csv not found")

    photo = Image.open(MASK_PATH).convert("RGB")
    w, h = photo.size
    # upscale for detail
    if min(w,h) < MIN_SIDE:
        s = MIN_SIDE / min(w,h)
        photo = photo.resize((int(w*s), int(h*s)), Image.LANCZOS)
        w, h = photo.size

    color_img = np.array(photo)
    freq_all  = load_freqs(FREQS_CSV)
    mask_f    = brightness_mask(photo)

    # split dictionary so giants don’t hog early
    items = sorted(freq_all.items(), key=lambda x: x[1], reverse=True)
    big = OrderedDict(items[:120])                 # fewer giants, already compressed
    mid = OrderedDict(items[120:1200])
    tiny= OrderedDict(items[1200:] if len(items)>1200 else items[200:])

    canvas = Image.new("RGBA", (w, h), (0,0,0,0))

    # tiny first (background/edges), then mid, then big on top
    tiny_layer = render_layer(
        tiny, mask_f, 0.35, 0.80,
        rel_scaling=REL_SCALE_TINY,
        max_words=3500, min_font=MIN_FONT, max_font=60,
        font_path=FONT_PATH, color_img=color_img
    )
    canvas.alpha_composite(tiny_layer)

    mid_layer = render_layer(
        mid, mask_f, 0.50, 0.88,
        rel_scaling=REL_SCALE_MID,
        max_words=1800, min_font=8, max_font=100,
        font_path=FONT_PATH, color_img=color_img
    )
    canvas.alpha_composite(mid_layer)

    big_layer = render_layer(
        big, mask_f, 0.70, 1.00,
        rel_scaling=REL_SCALE_BIG,
        max_words=200, min_font=18, max_font=MAX_FONT,
        font_path=FONT_PATH, color_img=color_img
    )
    canvas.alpha_composite(big_layer)

    canvas.save(OUT_PNG)
    print("Saved:", OUT_PNG)

if __name__ == "__main__":
    main()
