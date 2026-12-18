"""Stage 1b — geometry of Detail-in-Overview nesting and frame padding check.

Uses the best template-match positions from stage1/overlap_tests.csv (carbide masks, matched etchant and
cross-etchant). Maps each Detail *crop* footprint into the Overview frame and reports the fraction of it that
lies inside the Overview *crop*. Also reports zero-valued (padding) pixels per raw frame and inside crops.
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *  # noqa

OUT = RES / "stage1"
REG = {r["roi"]: r for r in regions()}
ot = pd.read_csv(OUT / "overlap_tests.csv")
md = pd.read_csv(OUT / "acquisition_metadata.csv").drop_duplicates("roi").set_index("roi")
DS = 4
rows = []
for _, t in ot[(ot.test == "detail_in_overview") & ot.same_specimen].iterrows():
    det, ov = REG[t.template], REG[t.search]
    scale = t.nominal_scale * t.best_scale_factor          # detail px -> overview px
    th = int(round(det["original_hw"][0] * scale / DS)) * DS
    tw = int(round(det["original_hw"][1] * scale / DS)) * DS
    y0, x0 = t.pos_y_full, t.pos_x_full                    # top-left of detail frame in overview frame
    dt, dl, dh, dw = det["crop_yxhw"]
    cy0, cx0 = y0 + dt * scale, x0 + dl * scale
    cy1, cx1 = cy0 + dh * scale, cx0 + dw * scale
    ot_, ol, oh, ow = ov["crop_yxhw"]
    iy = max(0, min(cy1, ot_ + oh) - max(cy0, ot_)); ix = max(0, min(cx1, ol + ow) - max(cx0, ol))
    inter = iy * ix; area = (cy1 - cy0) * (cx1 - cx0)
    rows.append(dict(detail=t.template, overview=t.search, same_etchant=bool(t.matched), max_ncc=t.max_ncc,
                     scale_detail_to_overview=scale,
                     detail_crop_area_in_overview_px=area, frac_detail_crop_inside_overview_crop=inter / area,
                     detail_crop_center_y=(cy0 + cy1) / 2, detail_crop_center_x=(cx0 + cx1) / 2))
geo = pd.DataFrame(rows)
geo.to_csv(OUT / "nesting_geometry.csv", index=False)

prow = []
for roi, r in REG.items():
    t, l, h, w = r["crop_yxhw"]
    for v in VIEWS:
        im = raw_image(r["views"][v]["file_id"])
        prow.append(dict(roi=roi, view=v, zero_frac_frame=float((im == 0).mean()),
                         zero_frac_crop=float((im[t:t + h, l:l + w] == 0).mean()),
                         sat_frac_crop=float((im[t:t + h, l:l + w] == 255).mean())))
pd.DataFrame(prow).to_csv(OUT / "padding_check.csv", index=False)
print(geo.round(3).to_string())
p = pd.DataFrame(prow)
print(p.groupby("roi")[["zero_frac_frame", "zero_frac_crop", "sat_frac_crop"]].max().round(4).to_string())
