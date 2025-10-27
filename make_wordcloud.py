# make_wordcloud_fill.py
# ------------------------------------------------------------
# Fills bright regions (faces) uniformly with words.
# Adjusted for smoother density and better scaling.
# ------------------------------------------------------------

import os, re, csv, glob, unicodedata, sys
from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
from wordcloud import WordCloud, ImageColorGenerator, STOPWORDS
import cv2

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# =========================
# SETTINGS
# =========================
INPUT_DIR   = "chat_html"
MASK_PHOTO  = "mask.png"
MASK_READY  = "mask_ready.png"
OUTPUT_PNG  = "wordcloud.png"
OUTPUT_CSV  = "word_frequencies.csv"
MAX_WORDS   = 3500           # dense fill
MIN_FONT    = 2
MIN_SIDE    = 1800

SHADOW_LIFT = 0.65
GAMMA       = 1.1
CENTER_BOOST = 1.25
SMOOTH_BLUR  = 2

# WordCloud layout tuning
RELATIVE_SCALING = 0.25      # smaller => even distribution
PREFER_HORIZONTAL = 0.85
WORD_MARGIN = 0               # tighter spacing
RANDOM_STATE = 42

# =========================
# STOPWORDS / TOKEN FILTER
# =========================
STOP_EXTRAS = {
    "ok","yeah","lol","idk","lmao","btw","alr","def","ikr","sm","kk",
    "haha","lmfao","omg","nah","bruh","yea","yup"
}
MONTHS = {"january","february","march","april","may","june","july",
          "august","september","october","november","december",
          "jan","feb","mar","apr","jun","jul","aug","sep","sept","oct","nov","dec"}
STOPWORDS = STOPWORDS.union(STOP_EXTRAS).union(MONTHS)
TOKEN_REGEX = r"[^\W\d_]{2,}"

# =========================
# HTML → TEXT
# =========================
def get_html_files(folder):
    files=[]
    for pat in ("*.html","*.htm"):
        files += glob.glob(os.path.join(folder, "**", pat), recursive=True)
    return files

def extract_text(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "lxml")
    for tag in soup(["script","style","noscript"]): tag.decompose()
    return soup.get_text(" ")

def clean_text(t):
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+|#\w+", " ", t)
    t = re.sub(r"&[#\w]+;", " ", t)
    return re.sub(r"\s+", " ", t).strip()

files = get_html_files(INPUT_DIR)
if not files:
    raise SystemExit("❌ no html files found")

text = " ".join(clean_text(extract_text(f)) for f in files)
tokens = [t for t in re.findall(TOKEN_REGEX, text) if t.lower() not in MONTHS]
text = " ".join(tokens)
print(f"✅ tokens: {len(tokens)}")

# =========================
# BUILD MASK
# =========================
def build_mask(photo, out):
    img = cv2.imread(photo)
    if img is None:
        raise SystemExit("❌ cannot read photo")
    h,w = img.shape[:2]
    scale = max(1.0, MIN_SIDE/min(h,w))
    if scale>1: img=cv2.resize(img,(int(w*scale),int(h*scale)))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 50, 50)
    gray = cv2.equalizeHist(gray)
    g = (gray/255.0)**GAMMA
    g = np.clip(g*(1-SHADOW_LIFT)+SHADOW_LIFT,0,1)
    y,x = np.mgrid[0:g.shape[0],0:g.shape[1]]
    cx,cy = g.shape[1]/2,g.shape[0]/2
    vignette = np.exp(-0.5*((x-cx)**2/(0.45*g.shape[1])**2 + (y-cy)**2/(0.45*g.shape[0])**2))
    g = np.clip(g*(1-(CENTER_BOOST-1))+vignette*(CENTER_BOOST-1),0,1)
    if SMOOTH_BLUR>0: g=cv2.GaussianBlur(g,(0,0),SMOOTH_BLUR)
    border=np.mean(np.hstack([g[:,:100],g[:,-100:]]))
    center=np.mean(g[g.shape[0]//4:3*g.shape[0]//4,g.shape[1]//4:3*g.shape[1]//4])
    if border>center:
        g=1-g
        print("↺ auto-inverted mask")
    mask=(g*255).astype(np.uint8)
    cv2.imwrite(out,mask)
    print("🖼 saved mask:",out)
    return mask,(mask.shape[1],mask.shape[0])

mask,(cw,ch)=build_mask(MASK_PHOTO,MASK_READY)

# =========================
# WORDCLOUD
# =========================
wc = WordCloud(
    width=cw, height=ch,
    background_color=None, mode="RGBA",
    mask=mask,
    stopwords=STOPWORDS, regexp=TOKEN_REGEX,
    max_words=MAX_WORDS, min_font_size=MIN_FONT,
    relative_scaling=RELATIVE_SCALING,
    prefer_horizontal=PREFER_HORIZONTAL,
    collocations=False,
    margin=WORD_MARGIN,
    random_state=RANDOM_STATE
)

try:
    wc.generate(text)
except ValueError as e:
    print("⚠ fallback:", e)
    wc.mask=None
    wc.generate(text)

# recolor from photo
try:
    color_img = Image.open(MASK_PHOTO).convert("RGB").resize(wc.to_array().shape[1::-1])
    wc = wc.recolor(color_func=ImageColorGenerator(np.array(color_img)))
except Exception:
    pass

Image.fromarray(wc.to_array()).save(OUTPUT_PNG)
print("✅ saved:", OUTPUT_PNG)

with open(OUTPUT_CSV,"w",newline="",encoding="utf-8") as f:
    writer=csv.writer(f)
    writer.writerow(["word","score"])
    writer.writerows(wc.words_.items())
print("✅ saved:", OUTPUT_CSV)
