import csv, html
from pathlib import Path
OUT=Path(__file__).parent
rows=list(csv.DictReader(open(OUT/'phase_c_recall.csv',encoding='utf-8')))
agg={(r['group'],str(r['group_value']),r['arm']):r for r in rows if r['row_type']=='aggregate'}
RANKS=(1,2,3,5,7,10); BINS=('0-99','100-249','250-499','500+'); ARMS=('M1','RawTrunc','DenseTop5','M2','M3','FullTop10')
def table(kind, groups):
 if kind=='offset':kind='offset_bin'
 s=['| group | '+' | '.join(ARMS)+' |','|---|'+'|'.join(['---:']*len(ARMS))+'|']
 for g in groups:
  cells=[]
  for a in ARMS:
   z=agg[(kind,str(g),a)]
   cells.append('NA' if int(z['n'])==0 else f"{float(z['recall_pct']):.1f} ({float(z['ci_low']):.1f}–{float(z['ci_high']):.1f})")
  s.append('| '+str(g)+' | '+' | '.join(cells)+' |')
 return '\n'.join(s)
# Plain SVG chart avoids GUI/font backends and keeps a portable standalone figure.
W,H=900,560; L,R,T,B=85,25,45,95; PW,PH=W-L-R,H-T-B
colors={'M1':'#1769aa','RawTrunc':'#777777','DenseTop5':'#aaaaaa','M2':'#2e8b57','M3':'#c62828','FullTop10':'#7b1fa2','RandomShuffle':'#ed8b00'}
def x(v):return L+(v-1)/9*PW
def y(v):return T+(100-v)/100*PH
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<text x="450" y="25" text-anchor="middle" font-family="Arial" font-size="18">Evidence recall by target rank</text>']
for v in range(0,101,20):
 yy=y(v);parts+= [f'<line x1="{L}" y1="{yy:.1f}" x2="{W-R}" y2="{yy:.1f}" stroke="#ddd"/>',f'<text x="{L-12}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{v}</text>']
parts += [f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#222"/>',f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#222"/>']
for rank in RANKS: parts.append(f'<text x="{x(rank):.1f}" y="{H-B+22}" text-anchor="middle" font-family="Arial" font-size="12">{rank}</text>')
for arm in ARMS:
 pts=[]
 for rank in RANKS:
  z=agg[('rank',str(rank),arm)]
  if z['recall_pct']!='':pts.append((x(rank),y(float(z['recall_pct']))))
 if not pts:continue
 width=3 if arm in ('M1','M3') else 1.6
 parts.append('<polyline fill="none" stroke="'+colors[arm]+'" stroke-width="'+str(width)+'" points="'+' '.join(f'{a:.1f},{b:.1f}' for a,b in pts)+'"/>')
 for a,b in pts:parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{colors[arm]}"/>')
# legend
for i,arm in enumerate(ARMS):
 xx=110+(i%4)*185; yy=H-42+(i//4)*20
 parts += [f'<line x1="{xx}" y1="{yy}" x2="{xx+25}" y2="{yy}" stroke="{colors[arm]}" stroke-width="3"/>',f'<text x="{xx+32}" y="{yy+4}" font-family="Arial" font-size="12">{html.escape(arm)}</text>']
parts += [f'<text x="{W/2}" y="{H-8}" text-anchor="middle" font-family="Arial" font-size="12">RawTrunc and DenseTop5 are shown only for target ranks 1–5.</text>',f'<text x="{W/2}" y="{H-B+48}" text-anchor="middle" font-family="Arial" font-size="13">Gold passage target rank</text>',f'<text x="20" y="{H/2}" text-anchor="middle" transform="rotate(-90 20 {H/2})" font-family="Arial" font-size="13">Answer-evidence recall (%)</text>','</svg>']
(OUT/'phase_c_recall.svg').write_text('\n'.join(parts),encoding='utf-8')
summary=f'''# Phase C: gold-position permutation test (recall only)\n\nThe analysis uses 205 test items whose gold string occurs in the top 10. We kept the highest-ranked gold-bearing passage per item. 52 items had additional gold passages removed and replaced by clean passages from ranks 11–100 in rank order; 0 items were dropped.\n\n**Sanity checks.** M2 natural-context rebuilds matched saved contexts for 205/205 items; M3 natural-context rebuilds matched saved contexts for 205/205 items. For the 153 single-gold-passage items, natural-rank M1 reproduced 153/153 saved contexts exactly.\n\nGold offset bins use the phase B manuscript definition: o200k tokens in the normalized top-10 concatenation before the first normalized gold match, with passages joined by a blank line. The four bin sizes are 155, 29, 8, and 13. Intervals are 95% item-level percentile bootstrap intervals (10,000 resamples; seed 20261110). In the offset-bin table, each item contributes its mean recall across defined target ranks. RawTrunc and DenseTop5 average over target ranks 1, 2, 3, and 5; the other arms average over all six ranks.\n\nPermuted contexts are artificial. M2 and M3 score passages individually, so their curves are near-flat by construction; remaining variation comes from score ties, packing order, and where the 512-token budget cut falls. FullTop10 is an upper reference.\n\n## Recall by target rank (percent, 95% CI)\n\n{table('rank',RANKS)}\n\n## Recall by natural gold token-offset bin (percent, 95% CI)\n\n{table('offset',BINS)}\n\nThe complete item and aggregate data are in `phase_c_recall.csv`; the figure is `phase_c_recall.svg`.\n\nThe phase C compute run took about 60 minutes. Peak memory was not available from the completed process. The locally loaded reranker was released when the process exited.\n'''
(OUT/'summary.md').write_text(summary,encoding='utf-8')
print(summary)
