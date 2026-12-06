"""Remote-only figure/reduction pass. Reads a committed immutable evidence snapshot."""
import gzip, csv, json, math, os, pathlib, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=pathlib.Path(__file__).resolve().parent
INPUT=HERE/'inputs'
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00']
STATE=['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']

def agreements(row):
    m=row['metrics'] or {};node=row['node']
    strict=m.get('label_agreement_strict'); resolved=m.get('label_agreement_resolved')
    if node=='n01':strict=m.get('label_agreement_slow_lower');resolved=m.get('label_agreement') if m.get('slow_share')==0 else None
    elif node=='n02':
        strict=m.get('label_agreement_strict')
        if all(m.get(k)==0 for k in ['n_slow','n_timeout','n_cell_errors']):resolved=strict
    elif node=='n03':strict=m.get('label_agreement')
    elif node=='n04':strict=m.get('label_agreement_all_cells')
    elif node in ['n08','n08d']:strict=m.get('label_agreement')
    elif node in ['n11','n17']:strict=m.get('label_agreement_lower');resolved=m.get('label_agreement')
    return strict,resolved

def ratio(matches,total,resolved):
    assert 0<=matches<=resolved<=total
    return (matches/total if total else None,matches/resolved if resolved else None)

def latest_valid(rows,node):
    # A newer running/failed replacement must remain missing, not resurrect an older arm.
    latest={}
    for r in rows:
        if r['node']==node:latest[r['arm']]=r
    return [r for r in latest.values() if r['status']=='done' and not r['flags'] and 'control' not in r['arm'] and 'receipt' not in r['arm']]

def check_logic():
    assert ratio(8,12,10)==(2/3,.8)
    assert ratio(0,3,0)==(0,None)
    assert agreements({'node':'n11','metrics':{'label_agreement_lower':.12,'label_agreement':.5}})==(.12,.5)
    assert agreements({'node':'n03','metrics':{'label_agreement':.8,'label_agreement_upper':1}})==(.8,None)
    assert agreements({'node':'n17','metrics':{'label_agreement_lower':.83,'label_agreement':1}})==(.83,1)
    rows=[dict(node='n01',arm='a',status='done',flags=[]),dict(node='n01',arm='a',status='failed',flags=[])]
    assert latest_valid(rows,'n01')==[]

def main():
    start=time.monotonic();check_logic()
    out=pathlib.Path(os.environ['LOOP_RUN_DIR']);figs=out/'figures';tables=out/'results';figs.mkdir(parents=True,exist_ok=True);tables.mkdir(exist_ok=True)
    progress=out/'progress.jsonl'
    def update(f):
        with progress.open('a') as h:h.write(json.dumps({'fraction':f*float(os.environ.get('ASSEMBLY_PROGRESS_SCALE','1')),'metrics':{'sections_current_share':f}})+'\n')
    update(0)
    manifest=json.loads((INPUT/'manifest.json').read_text());rows=json.loads(gzip.decompress((INPUT/'ledger.json.gz').read_bytes()));byid={r['id']:r for r in rows}
    blocks=manifest['blocks'];assert len(blocks)==16 and {b['id'] for b in blocks}==set(map(str,range(1,13)))|{'R5','R6','R7','R8'}
    assert any(r['status']=='done' and r['metrics'] for r in rows),'No measured evidence'
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.savefig(figs/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(figs/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    cells=[]
    for f in sorted((INPUT/'f1').glob('*.csv')):
        run=f.stem.split('_')[-1];source=byid[run]
        if source['status']!='done' or source['flags']:continue
        with f.open() as h:
            for r in csv.DictReader(h):r['run']=run;cells.append(r)
    if cells:
        legacy=[]
        for size in [.001,1.0]:
            subset=[r for r in cells if float(r['start_size'])==size]
            resolved=[r for r in subset if r['slow'].lower()!='true' and r['solver_success'].lower()=='true']
            matched=sum(r['label_match'].lower()=='true' for r in resolved)
            strict,conditional=ratio(matched,len(subset),len(resolved))
            legacy.append({'start_size':size,'cells':len(subset),'resolved':len(resolved),'matches':matched,'strict':strict,'resolved_only':conditional})
        (tables/'f1-original-agreement.json').write_text(json.dumps({'scores':legacy,'definition':'Original tail classifier with slow cells excluded only from resolved-only denominator. Revised C5 sign/growth qualification not inferred.','source_runs':sorted({r['run'] for r in cells})},indent=2))
        fig,axes=plt.subplots(3,3,figsize=(10,7),sharex=True,sharey=True)
        palette=['#BDBDBD','#0072B2','#D55E00','#CC79A7']
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        for rowi,n in enumerate([3,5,9]):
            for coli,tau in enumerate([.05,.1,.3]):
                ax=axes[rowi,coli];grid=np.zeros((5,25));strengths=[.05,.1,.2,.3,.45];alphas=np.logspace(-2,4,25)
                for r in cells:
                    if int(r['n'])!=n or float(r['tau'])!=tau or float(r['lam'])!=1 or float(r['start_size'])!=.001:continue
                    i=strengths.index(float(r['c']));j=int(np.argmin(abs(alphas-float(r['alpha']))))
                    label=r['label']; unresolved=r['slow'].lower()=='true' or r['solver_success'].lower()!='true'
                    grid[i,j]=0 if unresolved else 1 if label=='converged' else 2 if label in ['limit_cycle','limit cycle','oscillatory'] else 3
                ax.imshow(grid,origin='lower',aspect='auto',cmap=ListedColormap(palette),vmin=-.5,vmax=3.5,extent=[-.5,24.5,-.5,4.5])
                ax.set_title(f'n={n}, tau={tau:g}');ax.set_yticks(range(5),strengths);ax.set_xticks([0,8,16,24],['0.01','1','100','10000'])
                if coli==0:ax.set_ylabel('Cycle strength c')
                if rowi==2:ax.set_xlabel('Reward/policy speed alpha (log grid)')
        fig.suptitle('F1 partial observed phase diagram: on-policy, small start',y=1.01)
        fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(palette,['missing / slow','converged','oscillatory tail','other nonconvergence'])],loc='lower center',bbox_to_anchor=(.5,-.055),ncol=4)
        fig.tight_layout();save(fig,'rolling-1-phase')
        with (tables/'f1-source-runs.json').open('w') as h:json.dump(sorted({r['run'] for r in cells}),h)
    exported=[]
    metrics_by_block={
      '1':['boundary_match_share','label_agreement_slow_lower'],
      '2':['label_agreement_strict','label_agreement_maps'],
      '3':['window_share_by_kappa','label_agreement'],
      '4':['label_agreement_all_cells','label_agreement_finite_k'],
      '5':['borda_rank_agreement','cubic_slope_median'],
      '6':['label_agreement_flow_poly','dpo_nonconvergent'],
      '7':[], '8':['oscillation_amplitude','label_agreement'],
      '9':['kappa_excess'], '10':[], '11':['label_agreement_lower','label_agreement'],
      '12':['kappa_excess_mean_raw','kappa_excess_mean_arena'], 'R5':['share_no_condorcet','share_no_condorcet_single_order'], 'R6':[], 'R7':[], 'R8':['share_no_condorcet_above_null']}
    for index,b in enumerate(blocks):
        chosen=[]
        for node in b['nodes']:chosen+=latest_valid(rows,node)
        records=[]
        for r in chosen:
            strict,resolved=agreements(r)
            records.append({'run':r['id'],'node':r['node'],'arm':r['arm'],'strict_label_agreement':strict,'resolved_only_label_agreement':resolved,'reported_label_agreement':r['metrics'].get('label_agreement'),'metrics':r['metrics'],'state':r['state_variables'],'commit':r['commit']})
        (tables/f"block-{b['id']}-arms.json").write_text(json.dumps(records,indent=2,allow_nan=False))
        fig,axes=plt.subplots(1,2,figsize=(9,3.1));ax=axes[0];right=axes[1]
        key=b['id'];plotted=False
        if key=='7':
            m=json.loads((INPUT/'tables/07b/r2194-early-summary.json').read_text());strict,resolved=ratio(m['small_resolved_cells']-m['small_mismatches'],m['small_start_cells'],m['small_resolved_cells'])
            ax.bar(['strict\n657/748','resolved only\n657/657'],[strict,resolved],color=COLORS[:2]);ax.set_ylim(0,1.05);ax.set_ylabel('Agreement (completed subset)');plotted=True
            (tables/'block-7-agreement.json').write_text(json.dumps({'strict':strict,'resolved_only':resolved,'all_cells':748,'resolved_cells':657,'source':'results/07b/r2194-early-summary.json','scope':'completed small-start controlled-step subset; not whole-grid'}))
        elif key=='5':
            ax.bar(['Borda rank\n317/317','Cubic exponent','Bias exponent'],[1,2.973554,2.000430],color=COLORS[:3]);ax.set_ylabel('Value (different measures)');plotted=True
        elif key=='10':
            ax.errorbar([0],[-.000613936],yerr=[[.000613936*-1-(-.006282877)],[.005278361-(-.000613936)]],fmt='o',color=COLORS[0]);ax.axhline(0,color='gray',lw=.7);ax.set_xticks([0],['r1032 corrected']);ax.set_ylabel('Pooled-minus-group cyclic excess');plotted=True
        elif key=='R6':
            measured=[r for r in chosen if r['metrics'].get('label_agreement_lower') is not None]
            if measured:
                ax.plot(range(len(measured)),[r['metrics']['label_agreement_lower'] for r in measured],'o',label='strict lower',color=COLORS[0])
                ax.plot(range(len(measured)),[r['metrics']['label_agreement'] for r in measured],'x',label='resolved only',color=COLORS[1])
                ax.set_xlabel('Selected-matrix arm index (not prevalence)');ax.set_ylabel('Dynamics agreement');ax.set_ylim(0,1.05);ax.legend(fontsize=8);plotted=True
        elif key=='R7':
            m=byid['r3285']['metrics'];ax.bar(['No strict\nwinner','Any strict\ncycle','No weak\nwinner'],[m['share_no_condorcet'],m['share_any_cycle'],m['share_no_weak_condorcet']],color=COLORS[:3]);ax.set_ylabel('Exploratory criteria share (overlapping events)');plotted=True
        else:
            for j,metric in enumerate(metrics_by_block[key]):
                points=[(r['id'],r['metrics'].get(metric)) for r in chosen];points=[(r,v) for r,v in points if isinstance(v,(int,float)) and math.isfinite(v)]
                if points:
                    ax.plot(range(len(points)),[v for _,v in points],'.',label=metric,color=COLORS[j]);plotted=True
            if plotted:
                ax.set_xlabel('Completed arm index (run IDs in source table)');ax.set_ylabel('Reported arm metric');ax.legend(fontsize=7,loc='best')
        if not plotted:
            ax.text(.5,.5,'Production result pending\nNo scientific score imputed',ha='center',va='center',transform=ax.transAxes);ax.set_axis_off()
        counts=b['counts'];status=['done','running','queued','failed','cancelled'];values=[counts.get(k,0) for k in status]
        right.barh(status,values,color=[COLORS[0],COLORS[2],'#AAAAAA',COLORS[1],COLORS[3]]);right.set_xlabel('Submitted arms (includes controls/retries)');right.set_title('Partial coverage')
        fig.suptitle(b['title']+(' — final local grid' if b.get('final') else ' — partial'),y=1.04);fig.tight_layout();save(fig,'rolling-'+key)
        exported.append({'block':key,'figure':'figures/rolling-'+key+'.png','source':'results/block-'+key+'-arms.json','production_rows':len(records),'final':bool(b.get('final'))})
        update((index+1)/len(blocks))
    files=list(figs.glob('*'));assert len(files)>=30 and all(f.stat().st_size>1000 for f in files)
    (tables/'figure-manifest.json').write_text(json.dumps({'snapshot':manifest['asof_utc'],'source_last_run':manifest['ledger_last_id'],'figures':exported,'updated_sections':manifest.get('updated_sections'), 'ledger_source':manifest.get('ledger_source'), 'R7_figure_source_run':'r3285','F1_phase_rows':len(cells),'note':'R5 plots per-arm observed rates, not a full-sample prevalence. R6 shows selected-matrix dynamics, not independent prevalence samples. R7 shows overlapping events from a qualification check.'},indent=2))
    result={'metrics':{'sections_current_share':1.0,'sections_present':16,'sections_final':sum(bool(b.get('final')) for b in blocks),'figure_pairs':len(files)//2,'f1_rows_rendered':len(cells)},'state':{k:None for k in STATE},'cost':0.0,'tracking_url':'','snapshot_utc':manifest['asof_utc'],'state_note':'No new dynamics simulated; per-arm measured states preserved in block tables. No cross-block average is meaningful.','cpu_wall_seconds':time.monotonic()-start}
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result))

if __name__=='__main__':main()
