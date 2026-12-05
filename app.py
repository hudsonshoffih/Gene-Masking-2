"""Gene-Masking — testing dashboard.

Run:  .venv/bin/streamlit run app.py
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import io
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core import paper_legacy  # noqa: E402
from core.augment import CONDITIONS  # noqa: E402
from core.pipeline import VERSION, load_image, run, to_json  # noqa: E402
from core.tube_pipeline import DYES, THRESHOLDS  # noqa: E402

LOG_DIR = ROOT / "logs"
EXAMPLES = {
    **{f"Paper discs · {Path(p).stem[:30]}": p for p in sorted(glob.glob(str(ROOT / "data/paper/*.jpg")))},
    **{f"Tube row · {Path(p).stem}": p for dye_ in ("calcein", "xylenol")
       for p in sorted(glob.glob(str(ROOT / f"data/tube_composites/{dye_}_rack_*.jpg")))[:4]},
    **{f"Single tube · {Path(p).stem}": p for p in sorted(glob.glob(str(ROOT / "data/tube/*/*.jpg")))[::6]},
}

# What each result means, in plain words. Colours are only for the key chips.
TEST_INFO = {
    "calcein": {"title": "Calcein tube test", "name": "Calcein",
                "positive": ("green", (95, 185, 85)), "negative": ("golden", (205, 160, 60))},
    "xylenol": {"title": "Xylenol Orange tube test", "name": "Xylenol Orange",
                "positive": ("pale yellow", (230, 210, 95)), "negative": ("red", (200, 70, 85))},
    "paper": {"title": "Paper disc test", "name": "the paper disc test",
              "positive": ("blue", (70, 120, 220)), "negative": ("violet", (170, 90, 200))},
}
VERDICT_STYLE = {"positive": ("POSITIVE", "#1f9d55"), "negative": ("NEGATIVE", "#c0392b"),
                 "borderline": ("UNCLEAR", "#e67e22")}

st.set_page_config(page_title="Gene-Masking · testing", page_icon="🧪", layout="wide")


# ------------------------------------------------------------------ helpers
def png_bytes(rgb) -> bytes:
    buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format="PNG"); return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=64)
def cached_run(data: bytes, fmt: str | None, dye: str | None, expected: int | None):
    rgb = load_image(data)
    return rgb, run(rgb, format_override=fmt, dye=dye, expected_discs=expected)


def chip(rgb, label: str = "", size: int = 22) -> str:
    r, g, b = rgb
    box = (f"<span style='display:inline-block;width:{size}px;height:{size}px;border-radius:6px;"
           f"background:rgb({r},{g},{b});border:1px solid rgba(128,128,128,.6);vertical-align:middle'></span>")
    return box + (f" <span style='vertical-align:middle'>{label}</span>" if label else "")


def verdict_badge(result: str, big: bool = False) -> str:
    text, colour = VERDICT_STYLE[result]
    pad, fs = ("8px 22px", "1.6em") if big else ("2px 10px", "0.95em")
    return (f"<span style='background:{colour};color:white;padding:{pad};border-radius:10px;"
            f"font-weight:700;font-size:{fs};letter-spacing:.5px'>{text}</span>")


def show_width(img) -> int:
    """Small photos are shown small (no blurry blow-up); big ones capped."""
    w = img.shape[1]
    return int(min(640, max(260, w * 3 if w < 200 else w)))


def generic_colour(rgb) -> str:
    """Plain colour name from the measured swatch (used when the dye choice looks wrong)."""
    import colorsys
    h, sat, _ = colorsys.rgb_to_hsv(*[c / 255 for c in rgb]); h *= 360
    name = ("red" if h < 20 or h >= 330 else "orange" if h < 30 else "yellow" if h < 55 else
            "yellow-green" if h < 75 else "green" if h < 170 else "blue" if h < 250 else "violet")
    return ("pale " + name) if sat < 0.3 and name not in ("yellow",) else name


def colour_word(it: dict, ti: dict, r: dict, fmt: str) -> str:
    """What to call this sample's colour, in everyday words."""
    if fmt == "tube" and r.get("dye_check") == "disagrees":
        return generic_colour(it["rgb"])
    if it["result"] == "borderline":
        return "in-between"
    return ti[it["result"]][0]


def plain_warning(w: str) -> str:
    """Turn pipeline warnings into short, non-technical sentences."""
    if "look more like" in w:
        other = w.split("look more like ", 1)[1].split(" than ", 1)[0]
        return f"The colours look more like **{other}**. Did you choose the right dye?"
    if "borderline" in w.lower():
        return "Some samples have an in-between colour. Please check them by eye."
    if w.startswith("Detected") and "expected" in w:
        return w.replace("Detected", "Found").replace(" discs, expected ", " discs but expected ") + ""
    if "rotated 90" in w:
        return "The photo was sideways, so the app turned it for reading."
    return w


def save_feedback(name: str, data: bytes, res: dict, verdict: str, note: str, dye: str | None):
    LOG_DIR.mkdir(exist_ok=True); (LOG_DIR / "uploads").mkdir(exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    img_path = LOG_DIR / "uploads" / f"{ts}_{Path(name).name}"
    img_path.write_bytes(data)
    j = to_json(res); r = j.get("result", {})
    row = {"time": ts, "image": img_path.name, "format": j.get("format"), "format_source": j.get("format_source"),
           "dye": dye, "positive": r.get("positive"), "negative": r.get("negative"),
           "borderline": r.get("borderline"), "verdict": verdict, "note": note, "version": VERSION,
           "result_json": json.dumps(j)}
    f = LOG_DIR / "feedback.csv"; new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=row.keys())
        if new: w.writeheader()
        w.writerow(row)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(f"## 🧪 Gene-Masking\n<small>testing version {VERSION}</small>", unsafe_allow_html=True)

    st.markdown("**1 · What is in the photo?**")
    fmt_choice = st.radio("What is in the photo?", ["Let the app decide", "Paper discs (petri dish)", "Tubes"],
                          index=0, label_visibility="collapsed")
    fmt_override = {"Let the app decide": None, "Paper discs (petri dish)": "paper", "Tubes": "tube"}[fmt_choice]

    st.markdown("**2 · Which dye is in the tubes?**  \n<small>Only needed for tube photos</small>",
                unsafe_allow_html=True)
    dye_label = st.radio("Dye", ["Not chosen", "Calcein", "Xylenol Orange"], index=0,
                         label_visibility="collapsed")
    dye = {"Calcein": "calcein", "Xylenol Orange": "xylenol"}.get(dye_label)
    if dye:
        ti = TEST_INFO[dye]
        st.markdown(chip(ti["positive"][1], f"{ti['positive'][0]} = positive") + "<br>" +
                    chip(ti["negative"][1], f"{ti['negative'][0]} = negative"), unsafe_allow_html=True)

    with st.expander("Advanced settings"):
        expected = st.number_input("Discs expected on a paper dish", 1, 24, 8)
        show_details = st.checkbox("Show technical details", value=False)
        show_legacy = st.checkbox("Compare with the old notebook method (paper)", value=False)


# ------------------------------------------------------------------ tabs
tab_check, tab_tips, tab_tools = st.tabs(["🔬 Check a photo", "📷 How to take a good photo", "🛠 Testing tools"])

# ================================================================= CHECK A PHOTO
with tab_check:
    c1, c2 = st.columns([3, 2])
    uploads = c1.file_uploader("Upload one or more photos", type=["jpg", "jpeg", "png", "heic", "webp"],
                               accept_multiple_files=True)
    ex = c2.selectbox("…or try an example photo", ["—"] + list(EXAMPLES))
    items = [(u.name, u.getvalue()) for u in (uploads or [])]
    if ex != "—":
        items.append((Path(EXAMPLES[ex]).name, Path(EXAMPLES[ex]).read_bytes()))
    if not items:
        st.info("👆 Upload a photo of a **paper disc dish** or of **tubes**. "
                "For tubes, also choose the dye on the left.")

    for idx, (name, data) in enumerate(items):
        st.divider()
        with st.spinner(f"Reading {name}…"):
            try:
                rgb, res = cached_run(data, fmt_override, dye, int(expected))
            except Exception as e:  # keep the dashboard alive on bad files
                st.error(f"**{name}** could not be read: {e}")
                continue
        fmt = res["format"]
        r = res.get("result") or {}

        # ---------- needs input from the user
        if not res.get("ok"):
            st.markdown(f"#### {name}")
            if res.get("needs") == "dye":
                st.warning("🧪 This is a **tube** photo. Please choose the **dye** on the left "
                           "(Calcein or Xylenol Orange) to see the result.")
            elif res.get("needs") == "format":
                st.warning("🤔 The app could not tell if this is a **paper dish** or **tubes**. "
                           "Please choose it on the left under *What is in the photo?*")
            else:
                st.error("😕 " + (r.get("error") or res.get("error", "Could not read this photo.")))
                for w in r.get("warnings", []):
                    st.warning(w)
            st.image(rgb, width=show_width(rgb))
            continue

        # ---------- headline
        key = r["dye"] if fmt == "tube" else "paper"
        ti = TEST_INFO[key]
        items_list = r.get("tubes") or r.get("discs") or []
        noun = "Tube" if fmt == "tube" else "Disc"
        how = "chosen by you" if res["format_source"] == "operator" else "detected automatically"
        dye_note = " · dye chosen by you" if fmt == "tube" else ""
        what = "Tube photo" if fmt == "tube" else "Paper dish photo"

        left, right = st.columns([2, 3])
        with right:
            st.markdown(f"<div style='font-size:0.9em;opacity:.75'>{name}</div>"
                        f"<h3 style='margin:0.1em 0 0.4em 0'>{ti['title']}</h3>"
                        f"<div style='font-size:0.85em;opacity:.75'>{what} {how}{dye_note}</div>",
                        unsafe_allow_html=True)
            st.write("")
            if len(items_list) == 1:
                it = items_list[0]
                st.markdown(verdict_badge(it["result"], big=True), unsafe_allow_html=True)
                word = colour_word(it, ti, r, fmt)
                word = "an in-between colour" if word == "in-between" else word
                st.markdown(f"<p style='margin-top:14px;font-size:1.05em'>The {'liquid' if fmt == 'tube' else 'disc'} "
                            f"is {chip(it['rgb'])} <b>{word}</b>"
                            f"{', which means <b>' + it['result'] + '</b>' if it['result'] != 'borderline' else ' — please check it by eye'}"
                            f" for {ti['name']}.</p>", unsafe_allow_html=True)
            else:
                parts = [f"<span style='font-size:1.6em;font-weight:700;color:{VERDICT_STYLE['positive'][1]}'>"
                         f"{r['positive']} positive</span>",
                         f"<span style='font-size:1.6em;font-weight:700;color:{VERDICT_STYLE['negative'][1]}'>"
                         f"{r['negative']} negative</span>"]
                if r["borderline"]:
                    parts.append(f"<span style='font-size:1.6em;font-weight:700;color:{VERDICT_STYLE['borderline'][1]}'>"
                                 f"{r['borderline']} unclear</span>")
                st.markdown(" &nbsp;·&nbsp; ".join(parts) +
                            f"<div style='opacity:.75;margin-top:4px'>out of {len(items_list)} {noun.lower()}s found</div>",
                            unsafe_allow_html=True)

            st.markdown(f"<div style='margin-top:14px'>{chip(ti['positive'][1], ti['positive'][0] + ' = positive')}"
                        f" &nbsp;&nbsp; {chip(ti['negative'][1], ti['negative'][0] + ' = negative')}</div>",
                        unsafe_allow_html=True)

            # warnings in plain words
            for w in res.get("notes", []):
                st.info(w)
            for w in r.get("warnings", []):
                st.warning("⚠️ " + plain_warning(w))

            # per-item list
            if len(items_list) > 1:
                st.markdown("&nbsp;", unsafe_allow_html=True)
                rows_html = ""
                for it in items_list:
                    word = colour_word(it, ti, r, fmt)
                    rows_html += (f"<tr><td style='padding:4px 12px 4px 0'><b>{noun} {it['index']}</b></td>"
                                  f"<td style='padding:4px 12px'>{chip(it['rgb'], word, 18)}</td>"
                                  f"<td style='padding:4px 0'>{verdict_badge(it['result'])}</td></tr>")
                st.markdown(f"<table style='border:none'>{rows_html}</table>", unsafe_allow_html=True)

            st.write("")
            d1, d3 = st.columns(2)
            d1.download_button("⬇ Marked photo", png_bytes(r["overlay"]), file_name=f"{Path(name).stem}_result.png",
                               mime="image/png", key=f"png{idx}", width="stretch")
            d3.download_button("⬇ Result file", json.dumps(to_json(res), indent=1),
                               file_name=f"{Path(name).stem}_result.json", mime="application/json",
                               key=f"json{idx}", width="stretch")
            with st.expander("✍️ Is this result right? Tell us (helps testing)"):
                verdict = st.radio("Your answer", ["Yes, correct", "No, wrong count", "No, wrong result",
                                                   "No, wrong test type", "Other"], horizontal=True, key=f"v{idx}")
                note = st.text_input("Comment (e.g. tube 3 should be negative)", key=f"n{idx}")
                if st.button("Send", key=f"s{idx}"):
                    save_feedback(name, data, res, verdict, note, dye)
                    st.success("Thank you, saved.")

        with left:
            view = st.radio("Photo", ["Marked", "Original"], horizontal=True, key=f"view{idx}",
                            label_visibility="collapsed")
            img = r["overlay"] if view == "Marked" else rgb
            st.image(img, width=show_width(img))
            if view == "Marked":
                st.caption("Each box shows what the app read. Green = positive, red = negative, orange = unclear."
                           if fmt == "tube" else
                           "Blue ring = positive, purple ring = negative, orange = unclear.")

        with st.expander(f"📈 Intensity plot: how strong each {noun.lower()}'s colour change is", expanded=True):
            style = st.segmented_control(
                "Plot style", ["Grouped (positives first)", "Photo order"], default="Grouped (positives first)", required=True,
                key=f"plotstyle{idx}", label_visibility="collapsed")
            grouped = style != "Photo order"
            chart = r["plot_grouped"] if grouped else r["plot"]
            st.image(chart, width=760, alt=f"Intensity plot of each {noun.lower()}'s colour value against the threshold")
            if grouped:
                st.caption(f"{noun}s are sorted: positives first, then negatives (dashed grey line between groups). "
                           f"The number in brackets under each point is the {noun.lower()} number on the marked photo. "
                           f"The red line is the fixed threshold; the hatched band is the unclear zone.")
            else:
                st.caption(f"Each dot is one {noun.lower()} in photo order (numbers match the marked photo). Dots in "
                           f"the green area are positive, dots in the red area are negative, dots in the orange band "
                           f"are unclear. The further a dot is from the dashed line, the clearer the result.")
            st.download_button("⬇ Download this plot", png_bytes(chart),
                               file_name=f"{Path(name).stem}_intensity_{'grouped' if grouped else 'order'}.png",
                               mime="image/png", key=f"plot{idx}")

        if show_details:
            with st.expander("Technical details"):
                df = pd.DataFrame(items_list)
                cols = ["index", "result", "a_star", "b_star", "L"] + (["hue_lab", "margin", "looks_like"] if fmt == "tube" else [])
                st.dataframe(df[[c for c in cols if c in df.columns]].round(2), hide_index=True, width="stretch")
                if fmt == "tube":
                    t = THRESHOLDS[r["dye"]]
                    st.caption(f"Rule: positive if {t['feature']} {'<' if t['positive_if'] == 'below' else '>'} "
                               f"{t['threshold']} (unclear within ±{t['borderline']}).")
                else:
                    st.caption(f"Rule: positive if a* < {r['threshold']['value']} "
                               f"(unclear within ±{r['threshold']['borderline']}).")
                s1 = res["stage1"]
                st.caption(f"Paper/tube score {s1['score']:+.2f} (+ paper, − tube). Time {res['seconds']} s.")
                st.json(to_json(res), expanded=False)

        if show_legacy and fmt == "paper":
            with st.expander("Old notebook method on the same photo"):
                old = paper_legacy.analyze(rgb)
                if old.get("ok"):
                    st.write(f"Old method: {old['positive']} positive / {old['negative']} negative")
                    st.image(old["overlay"], width=show_width(old["overlay"]))

# ================================================================= PHOTO TIPS
with tab_tips:
    st.markdown("""
### For the best results

| ✅ Do | ❌ Avoid |
|---|---|
| Even, bright light (near a window or under a white lamp) | Direct sunlight or a flash causing glare |
| Plain white or light-grey background | Coloured or patterned backgrounds |
| Tubes standing **upright in one row**, liquid visible | Tubes overlapping or lying down |
| Phone 20–40 cm away, **tap to focus** | Blurry or shaky photos |
| Whole dish / all tubes inside the photo | Cutting off tubes or discs at the edge |

**What the colours mean**
""")
    for key in ("calcein", "xylenol", "paper"):
        ti = TEST_INFO[key]
        st.markdown(f"**{ti['title']}:** {chip(ti['positive'][1], ti['positive'][0] + ' = positive')} &nbsp;&nbsp; "
                    f"{chip(ti['negative'][1], ti['negative'][0] + ' = negative')}", unsafe_allow_html=True)
    st.markdown("""
If the app says **UNCLEAR** or shows a ⚠️ message (too bright, too dark, blurry, grainy), please retake the photo
or check the sample by eye.
""")

# ================================================================= TESTING TOOLS
with tab_tools:
    st.caption("For the development team: robustness checks and accuracy numbers.")
    sub_stress, sub_ref, sub_about = st.tabs(["Stress test", "Accuracy", "How it works"])

    with sub_stress:
        st.markdown("Re-reads one photo under simulated lighting, zoom, angle and quality changes. "
                    "✅ same answer · 🟠 app asks the user to check · ❌ different answer")
        src_opts = [n for n, _ in items]
        pick = st.selectbox("Photo", src_opts + list(EXAMPLES), key="stress_pick")
        conds = st.multiselect("Conditions", list(CONDITIONS), default=list(CONDITIONS))
        if st.button("Run stress test", type="primary"):
            data = dict(items).get(pick) or Path(EXAMPLES[pick]).read_bytes()
            base = load_image(data)
            ref = run(base, fmt_override, dye, int(expected))
            if not ref.get("ok"):
                st.error("Read the clean photo first: choose the photo type / dye on the left.")
            else:
                rr = ref["result"]; key = (ref["format"], rr["positive"], rr["negative"])
                prog = st.progress(0.0); rows = []; cols = st.columns(4)
                for i, cn in enumerate(conds):
                    img = CONDITIONS[cn](base)
                    o = run(img, fmt_override, dye, int(expected))
                    r2 = o.get("result") or {}
                    quality = [w for w in r2.get("warnings", [])
                               if any(k in w for k in ("overexposed", "dark", "blurry", "grainy"))]
                    if o.get("ok") and (o["format"], r2["positive"], r2["negative"]) == key and not r2["borderline"]:
                        status = "✅ same"
                    elif quality or (o.get("ok") and r2.get("borderline")) or o.get("needs") == "format":
                        status = "🟠 asks user"
                    else:
                        status = "❌ different"
                    rows.append({"condition": cn, "status": status, "positive": r2.get("positive"),
                                 "negative": r2.get("negative"), "unclear": r2.get("borderline"),
                                 "message": (quality or [""])[0][:60]})
                    with cols[i % 4]:
                        st.image(r2["overlay"] if o.get("ok") else img, caption=f"{cn} — {status}", width="stretch")
                    prog.progress((i + 1) / len(conds))
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                same = sum(r["status"].startswith("✅") for r in rows)
                st.success(f"Same answer under {same} of {len(rows)} conditions.")

    with sub_ref:
        rob = ROOT / "reports/robustness.csv"
        if rob.exists():
            df = pd.read_csv(rob)
            tot = df["status"].value_counts()
            st.markdown(f"**Full check:** {len(df)} photo variants (7 paper dishes + 24 tube rows × 18 conditions)")
            a, b, c = st.columns(3)
            a.metric("Correct", int(tot.get("correct", 0))); b.metric("Asked user to check", int(tot.get("flagged", 0)))
            c.metric("Wrong", int(tot.get("WRONG", 0)))
            piv = (df.assign(n=1).pivot_table(index="condition", columns=["kind", "status"], values="n",
                                              aggfunc="sum", fill_value=0))
            st.dataframe(piv.reindex([c for c in CONDITIONS if c in piv.index]), width="stretch")
        loio = ROOT / "reports/paper_loio.json"
        if loio.exists():
            L = json.load(open(loio)); G = sum(x["gt"] for x in L)
            S = lambda k: sum(x.get(k, 0) for x in L)
            st.markdown(f"**Paper dishes the app never saw before:** {S('found')}/{G} discs found, "
                        f"{S('correct')} correct, {S('borderline')} unclear, **{S('wrong')} wrong**.")
        st.caption("Re-run: `.venv/bin/python scripts/robustness.py`")

    with sub_about:
        st.markdown("""
1. **Photo type** — tube liquids are bright green/yellow/gold/red; paper discs are pale blue/violet.
2. **Lighting correction** — evens out shadows, removes yellow/blue light tint, fixes too-dark/too-bright photos.
3. **Paper** — an AI detector (trained on your labelled photos) finds each disc; its colour decides blue (positive) or violet (negative).
4. **Tubes** — the user chooses the dye; the app finds the liquid in each tube (ignoring reflections and shadows) and reads its colour.
5. **Safety checks** — instead of guessing, the app asks the user to check when a photo is too bright, dark, blurry or grainy, when colours are in-between, or when the dye choice looks wrong.

*Testing version:* tube rules come from 39 reference tube photos; the paper detector from 7 labelled dishes.
Every result saved with ✍️ helps improve the next version.
""")
