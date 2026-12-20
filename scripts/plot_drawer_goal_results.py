#!/usr/bin/env python3
"""Plot completed explicit-goal comparisons with conditional seed uncertainty."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();content=args.report.read_bytes();report=json.loads(content)
    if report['status']!='complete':raise ValueError('all prescribed trials must complete before plotting')
    labels={'native':'Native policy','random4':'Random action from 4',
            'drawer4':'Goal-ranked action from 4','drawer5':'Goal-ranked action from 5',
            'drawer4_all':'Insert goal-ranked full future','drawer4_wrist':'Insert goal-ranked wrist future',
            'random4_all':'Insert random full future'}
    figure,axis=plt.subplots(figsize=(8.2,5.3))
    for index,(arm,row) in enumerate(report['arms'].items()):
        if row['completed']!=row['planned']:raise ValueError('incomplete arm')
        rate=row['success_rate'];lo,hi=row['conditional_wilson_95ci']
        color='#d88643' if arm=='drawer4_all' else '#4f8591' if arm.startswith('drawer') else '#89949b'
        axis.barh(index,rate,height=.58,color=color)
        axis.errorbar(rate,index,xerr=np.maximum(0,[[rate-lo],[hi-rate]]),fmt='none',color='#25313d',capsize=3)
        axis.text(1.03,index,f"{row['successes']}/{row['planned']}",va='center')
    axis.set_yticks(range(len(labels)),[labels[k] for k in report['arms']]);axis.invert_yaxis()
    axis.set_xlim(0,1.12);axis.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
    axis.set_xlabel('Closed-loop task success within 520 action steps')
    axis.set_title('Bowl inside and drawer closed\nGoal-ranked futures versus their original actions',pad=14)
    axis.spines[['top','right','left']].set_visible(False);axis.tick_params(axis='y',length=0)
    axis.set_axisbelow(True);axis.grid(axis='x',alpha=.18)
    figure.text(.5,.025,'Fresh paired seeds at LIBERO-10 task 3, initial state 43.\n95% Wilson intervals reflect seed uncertainty within this state, not task generalization.',ha='center',fontsize=9)
    figure.tight_layout(rect=(0,.1,1,1));args.output_dir.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:figure.savefig(args.output_dir/f'method_comparison.{ext}',dpi=180,bbox_inches='tight')
    plt.close(figure)
    (args.output_dir/'method_comparison.json').write_text(json.dumps({'source_report_sha256':hashlib.sha256(content).hexdigest(),
        'plotter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'method_labels':labels,'report':report},indent=2)+'\n')


if __name__=='__main__':main()
