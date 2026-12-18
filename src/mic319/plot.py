"""Dependency-free SVG curve for the quick replay output."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

def create_svg(curve_csv: Path, output: Path) -> None:
    with curve_csv.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    names = [('micronet_s11', '#666666', 'Single MicroNet'),
             ('E_acquisition_experts', '#9b4e82', 'Acquisition experts'),
             ('B_median_pixel', '#1f7e54', 'Same-view pixel median'),
             ('micronet_ensemble', '#4c7ea8', 'Prior ensemble')]
    W, H = 800, 480
    def x(v): return 90 + (float(v) - .04) / 1.0 * 600
    def y(v): return 395 - (float(v) - 5) / 5.0 * 295
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="90" y="33" font-family="Arial,sans-serif" font-size="20">Frozen ranking, matched estimators</text>',
           '<line x1="90" y1="395" x2="690" y2="395" stroke="#333"/>',
           '<line x1="90" y1="95" x2="90" y2="395" stroke="#333"/>']
    for tick in range(5,11):
        yy=y(tick);parts.append(f'<line x1="86" y1="{yy:.1f}" x2="690" y2="{yy:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="65" y="{yy+4:.1f}" font-family="Arial,sans-serif" font-size="12">{tick}</text>')
    for name,color,label in names:
        q=sorted((r for r in rows if r['estimator']==name),key=lambda r:int(r['k']))
        points=' '.join(f"{x(r['cost_he_per_roi']):.1f},{y(r['disagreement_mae_pp']):.1f}" for r in q)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for r in q:parts.append(f"<circle cx=\"{x(r['cost_he_per_roi']):.1f}\" cy=\"{y(r['disagreement_mae_pp']):.1f}\" r=\"4\" fill=\"{color}\"/>")
        yy=50+22*names.index((name,color,label))
        parts.append(f'<line x1="500" y1="{yy}" x2="527" y2="{yy}" stroke="{color}" stroke-width="3"/><text x="534" y="{yy+4}" font-family="Arial,sans-serif" font-size="12">{escape(label)}</text>')
    parts.extend(['<text x="260" y="447" font-family="Arial,sans-serif" font-size="13">Official proxy cost (HE per ROI)</text>',
                  '<text x="12" y="270" transform="rotate(-90 12 270)" font-family="Arial,sans-serif" font-size="13">Macro fraction MAE (pp)</text>','</svg>'])
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text('\n'.join(parts)+'\n',encoding='utf-8')
