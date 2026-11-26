#!/usr/bin/env python3
"""Extract four-bin-count Figure B means from the actual manuscript validation table.

This is a transcription of reported aggregated results, NOT a rerun of the
underlying 200 simulation histories. It deliberately never fabricates histories.
"""
from pathlib import Path
import csv
import re

BASE=Path(__file__).resolve().parents[1]
SRC=BASE/'source_data'/'validation_results.tex'
OUTPUT=BASE/'source_data'/'Figure_B_means_extracted_from_validation_table.csv'
MAP={'H0 control':'H0 score-based control',
     'H1 omitted':'H1 omitted context',
     'C, $\\sigma=0$':'C equal weight (sigma 0)',
     'C, $\\sigma=0.5$':'C entity propensity (sigma 0.5)',
     'C, $\\sigma=1.0$':'C entity propensity (sigma 1.0)'}

def extract(text):
    anchor=r'\label{tab:validation_mechanisms}'
    assert anchor in text, 'Validation table not found'
    after=text.split(anchor,1)[1]
    tab=after.split(r'\midrule',1)[1].split(r'\bottomrule',1)[0]
    rows=[]
    for line in tab.splitlines():
        if '&' not in line or r'\\' not in line:continue
        x=[s.strip() for s in line.split('&')]
        # use original label to distinguish C sigma entries
        raw=x[0]
        values=[float(v.replace(r'\\','').strip()) for v in x[1:5]]
        assert len(values)==4
        assert raw in MAP, f'Unexpected mechanism: {raw}'
        for G,value in zip((5,10,20,50),values):
            rows.append({'source_table_label':raw,'mechanism':MAP[raw],
                         'context_bins':G,'mean_excess_proportion':f'{value:.6f}',
                         'source':'manuscript Table validation_mechanisms; 200-history means'})
    assert len(rows)==20, f'Expected 5 by 4 means, got {len(rows)}'
    return rows

def main():
    rows=extract(SRC.read_text(encoding='utf8'))
    with OUTPUT.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Extracted 20 validated aggregate means from manuscript Table validation_mechanisms:',OUTPUT)

if __name__=='__main__':main()
