"""Implemented shared-head SGD update with exact targets and measured Jacobians."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
import wandb
from scipy.special import softmax,expit
from sim.n24.torch_targets import targets,check as target_check
from sim.n24.test_shared import run as jacobian_check
from sim.n24.shared import make_design,blocks,solve_network,linearizations,tabular_average_rates,tabular_spectra,evaluate


def summarize(history):
    a=np.asarray(history,dtype=float);k=max(20,len(a)//5);tail=a[-k:];prev=a[-2*k:-k]
    amp=np.abs(tail-tail.mean(0)).sum(-1).mean(0);old=np.abs(prev-prev.mean(0)).sum(-1).mean(0);drift=np.abs(tail[-1]-tail[0]).sum(-1);ratio=amp/np.maximum(old,1e-15)
    labels=np.full(len(amp),'unresolved',dtype=object);labels[(amp<1e-4)&(drift<1e-4)]='converged';labels[(amp>.01)&(ratio>=.8)&(ratio<=1.25)]='oscillating'
    return amp,drift,ratio,labels


def setup(rows,features,algorithm,control=False):
    Q,slices,projection,R=make_design(features,rows);Ps,taus,bs=blocks(rows,algorithm)
    known=None
    if control:
        known=np.random.default_rng(41).normal(size=64)*.2
        for i,s in enumerate(slices):
            r=taus[i]*(Q[s]@known);Ps[i]=expit(r[:,None]-r[None,:])
    w,ev,hist=solve_network(Q,slices,Ps,taus,bs,algorithm)
    summary,arrays=linearizations(Q,slices,ev)
    arrays.update(Q=Q,w_star=w,projection=projection,whitening_R=R)
    if control:
        assert algorithm=='dpo';error=float(np.max(abs(w-known)))
        if error>1e-7:raise RuntimeError(f'Known shared BT fixed point error {error}')
        summary['control_weight_fixed_point_error']=error
    else:
        summary['tabular_average_slow_rates']=tabular_average_rates(rows,algorithm)
        summary['tabular_spectra']=tabular_spectra(rows,algorithm)
    summary['root_continuation']=hist
    return Q,slices,Ps,taus,bs,w,summary,arrays


def experiment(args,out,setup_values,rows,source_hash):
    start=time.monotonic();Q,slices,Ps,taus,bs,wstar,stability,arrays=setup_values;M=len(rows);device='cuda';dtype=torch.float64
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    run=wandb.init(project='cs329h-cycles',name=os.environ['LOOP_RUN_ID']+'-'+args.algorithm+'-'+args.sampling+('-control' if args.control else ''),mode='online',config={**vars(args),'panel_size':M,'cyclic_count':sum(r['stratum']=='cyclic' for r in rows),'update':'w += Q.T B (BR - Qw)','seed':0,'source_hash':source_hash})
    if run.settings.mode!='online':raise RuntimeError('Online W&B required')
    torch.manual_seed(0);qt=torch.tensor(Q,device=device,dtype=dtype);bflat=torch.tensor(np.concatenate([np.full(len(P),b) for P,b in zip(Ps,bs)]),device=device,dtype=dtype)
    rng=np.random.default_rng(0);delta=rng.normal(size=len(wstar));delta*=.001*np.sqrt(M)/np.linalg.norm(Q@delta)
    w=torch.nn.Parameter(torch.tensor(wstar+delta,device=device,dtype=dtype));opt=torch.optim.SGD([w],lr=1.)
    groups={};mask=torch.zeros((M,8),device=device,dtype=torch.bool)
    flat_to_padded=[]
    for i,s in enumerate(slices):
        n=s.stop-s.start;mask[i,:n]=True;flat_to_padded.extend([i*8+j for j in range(n)])
    scatter=torch.tensor(flat_to_padded,device=device,dtype=torch.long)
    def padded(x):
        result=torch.zeros(M*8,device=device,dtype=dtype);result[scatter]=x;return result.reshape(M,8)
    def policy(x):return torch.softmax(x.masked_fill(~mask,-torch.inf),-1)
    for n in [6,8]:
        ix=[i for i,P in enumerate(Ps) if len(P)==n]
        if ix:
            groups[n]={'ids':torch.tensor(ix,device=device),'P':torch.tensor(np.array([Ps[i] for i in ix]),device=device,dtype=dtype),'tau':torch.tensor(taus[ix],device=device,dtype=dtype),'r':None,'rt':None}
    with torch.no_grad():
        x=padded(qt@w);p=policy(x);m=p.clone();xt=torch.zeros_like(x)
        for i,row in enumerate(rows):
            n=len(Ps[i]);v=rng.normal(size=n);v-=v.mean();v*=.001/np.linalg.norm(v)
            center=Q[slices[i]]@wstar if args.control else np.array(row['configs'][args.algorithm]['x_star'])
            xt[i,:n]=torch.tensor(center+v,device=device)
        pt=policy(xt);mt=pt.clone();bstep=torch.tensor(bs,device=device,dtype=dtype)[:,None]
    histories={k:[] for k in ['policy','average','tabular','tabular_average']};fit=[];maxres=0.
    def record():
        for key,val in [('policy',p),('average',m),('tabular',pt),('tabular_average',mt)]:histories[key].append(val.detach().cpu().numpy())
    record();steps=100 if args.check else args.steps;loop_start=time.monotonic()
    for step in range(1,steps+1):
        with torch.no_grad():
            z=torch.zeros_like(x);zt=torch.zeros_like(x)
            for n,g in groups.items():
                ids=g['ids'];mu=(p if args.sampling=='onpolicy' else m)[ids,:n];mut=(pt if args.sampling=='onpolicy' else mt)[ids,:n]
                zn,r,en=targets(g['P'],mu,g['tau'],args.algorithm,g['r']);zz,rt,et=targets(g['P'],mut,g['tau'],args.algorithm,g['rt']);g['r']=r;g['rt']=rt;maxres=max(maxres,en,et)
                z[ids,:n]=zn;zt[ids,:n]=zz
            xt=(1-bstep)*xt+bstep*zt;pt=policy(xt);target=z.flatten()[scatter]
        opt.zero_grad();xx=qt@w;loss=.5*(bflat*(xx-target.detach())**2).sum();loss.backward();opt.step()
        with torch.no_grad():
            x=padded(qt@w);p=policy(x);m+=(p-m)/(step+1);mt+=(pt-mt)/(step+1)
            if not torch.isfinite(w).all():raise RuntimeError('Nonfinite shared policy weights')
            record();err=(x-z)**2;fit.append((err.sum(-1)/mask.sum(-1)).cpu().numpy())
        if step%20==0:
            met={'step':step,'target_projection_mse':float(np.mean(fit[-1])),'max_bt_residual':maxres,'elapsed_seconds':time.monotonic()-start};progress(step/steps,met);run.log(met,step=step)
        if time.monotonic()-start>1080:raise RuntimeError('Full training exceeds 20-minute shard budget')
    elapsed=time.monotonic()-loop_start
    np.savez_compressed(out/'linearization.npz',**arrays)
    (out/'stability.json').write_text(json.dumps(stability,indent=2))
    if args.check:
        metrics={'full_loop_check_pass':1.,'projected_loop_seconds':elapsed/steps*args.steps,'neural_tabular_label_agreement':None,'label_agreement':None,'panel_size':M,'max_bt_target_residual':maxres}
        state={'note':'Full-update throughput check only; no outcome scored',**{k:None for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']}}
    else:
        pa,pd,pr,pl=summarize(histories['policy']);ma,md,mr,ml=summarize(histories['average']);ta,td,tr,tl=summarize(histories['tabular']);tma,tmd,tmr,tml=summarize(histories['tabular_average'])
        observed=np.where(pl=='converged','stable',np.where(pl=='oscillating','unstable','unresolved'))
        if args.control:tablabels=np.full(M,'stable',dtype=object)
        elif args.sampling=='onpolicy':tablabels=np.array(['unstable' if r['configs'][args.algorithm]['map_spectral_radius']>1.1 else 'stable' for r in rows],dtype=object)
        else:tablabels=np.array(['stable' if r< -1e-6 else ('unstable' if r>1e-6 else 'unqualified') for r in stability['tabular_average_slow_rates']],dtype=object)
        agree=(observed==tablabels)&(observed!='unresolved');strata=np.array([r['stratum'] for r in rows]);E0=[];Et=[];per=[];p_end=p.cpu().numpy()
        norms=arrays['ntk_block_frobenius'];tailfit=np.mean(fit[-max(20,len(fit)//5):],axis=0)
        kappas=[r['cyclic_share_kappa'] for r in rows]
        if args.control:
            kappas=[]
            for P in Ps:
                logodds=np.log(P)-np.log1p(-P);score=logodds.mean(1);residual=logodds-(score[:,None]-score[None,:]);den=float(np.sum(logodds**2))
                kappas.append(float(np.sum(residual**2)/den) if den>1e-24 else 0.)
        netlabel=('stable' if stability['onpolicy_spectral_radius']<1-1e-6 else 'unstable' if stability['onpolicy_spectral_radius']>1+1e-6 else 'unqualified') if args.sampling=='onpolicy' else ('stable' if stability['average_fast_spectral_radius']<1 and stability['average_slow_max_real_eigenvalue']< -1e-6 else 'unqualified')
        for i,row in enumerate(rows):
            n=len(Ps[i]);pp=p_end[i,:n];ap=(Ps[i]-.5)@pp;E0.append(float(max(ap)));from scipy.special import logsumexp,xlogy
            Et.append(float(taus[i]*(logsumexp(ap/taus[i])-np.log(n))+taus[i]*np.sum(xlogy(pp,n*pp))))
            per.append({'id':row['id'],'judge':row['judge'],'stratum':row['stratum'],'tau':float(taus[i]),'b':float(bs[i]),'tabular_spectrum':None if args.control else stability['tabular_spectra'][i],'neural_label':str(pl[i]),'tabular_observed_label':str(tl[i]),'tabular_predicted_label':str(tablabels[i]),'network_global_predicted_label':netlabel,'agreement':bool(agree[i]),'policy_amplitude':float(pa[i]),'policy_drift':float(pd[i]),'policy_amplitude_ratio':float(pr[i]),'average_amplitude':float(ma[i]),'average_drift':float(md[i]),'average_label':str(ml[i]),'tabular_amplitude':float(ta[i]),'tabular_average_label':str(tml[i]),'target_projection_mse_tail':float(tailfit[i]),'cross_prompt_ntk_block_norm':float(np.sqrt(max(0.,np.sum(norms[i]**2)-norms[i,i]**2))),'cross_within_ntk_ratio':float(np.sqrt(max(0.,np.sum(norms[i]**2)-norms[i,i]**2))/max(norms[i,i],1e-15)),'within_prompt_ntk_block_norm':float(norms[i,i]),'leading_network_mode_participation':float(arrays['leading_mode_prompt_participation'][i]),'final_neural_fixed_point_l1':float(np.sum(abs(pp-softmax(Q[slices[i]]@wstar)))),'initial_neural_fixed_point_l1':float(np.sum(abs(histories['policy'][0][i,:n]-softmax(Q[slices[i]]@wstar)))),'exploitability_E0':E0[-1],'regularized_gap_Etau':Et[-1],'cyclic_share_kappa':kappas[i]})
        metrics={'neural_tabular_label_agreement':float(agree.mean()),'label_agreement':float(agree.mean()),'panel_size':M,'cyclic_prompts':int(sum(strata=='cyclic')),'cyclic_label_agreement':float(agree[strata=='cyclic'].mean()),'control_label_agreement':float(agree[strata=='control'].mean()),'average_convergence_share':float(np.mean(ml=='converged')),'unresolved_share':float(np.mean(pl=='unresolved')),'target_projection_mse_tail':float(tailfit.mean())}
        if args.control:
            expected=np.zeros_like(p_end)
            for i,s in enumerate(slices):expected[i,:len(Ps[i])]=softmax(Q[s]@wstar)
            metrics['control_target_l1']=float(np.max(abs(p_end-expected).sum(-1)))
            if metrics['control_target_l1']>1e-6:raise RuntimeError('Shared BT control failed to recover the known target')
        state={'exploitability_E0':float(np.mean(E0)),'regularized_gap_Etau':float(np.mean(Et)),'max_real_eigenvalue':stability['onpolicy_max_real_eigenvalue'] if args.sampling=='onpolicy' else stability['average_slow_max_real_eigenvalue'],'oscillation_amplitude':float(pa.mean()),'cyclic_share_kappa':float(np.mean(kappas)),'max_bt_target_residual':maxres,'network_stability':stability,'eigenvalue_scope':'actual discrete shared update' if args.sampling=='onpolicy' else 'limiting average-sampler slow generator; derived local diagnostic','network_global_predicted_label':netlabel}
        (out/'per-prompt.json').write_text(json.dumps(per,indent=2));np.savez_compressed(out/'trajectories.npz',**{k:np.asarray(v,dtype=np.float32) for k,v in histories.items()},target_projection_mse=np.asarray(fit,dtype=np.float32))
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(9,3.4));colors={'cyclic':'#0072B2','control':'#D55E00'}
        for s,c in colors.items():
            ids=strata==s;ax[0].scatter(ta[ids],pa[ids],s=14,label=s,color=c);ax[1].scatter(pa[ids],ma[ids],s=14,color=c)
        ax[0].set(xlabel='Tabular policy tail amplitude',ylabel='Neural policy tail amplitude');ax[0].legend();ax[1].set(xlabel='Neural policy tail amplitude',ylabel='Average m tail amplitude');fig.suptitle(args.algorithm.upper()+' / '+args.sampling+f' / {M} prompts');fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/('neural-dynamics.'+ext),dpi=160)
        plt.close(fig)
    metrics['elapsed_loop_seconds']=elapsed
    result={'metrics':metrics,'state':state,'cost':(time.monotonic()-start)/3600,'tracking_url':run.url,'config':{**vars(args),'seed':0,'source_hash':source_hash}};(out/'result.json').write_text(json.dumps(result,indent=2));progress(1,metrics);run.finish();return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--algorithm',choices=['ipo','dpo'],default='dpo');ap.add_argument('--sampling',choices=['onpolicy','average'],default='onpolicy');ap.add_argument('--steps',type=int,default=2000);ap.add_argument('--control',action='store_true');ap.add_argument('--check',action='store_true');args=ap.parse_args()
    start=time.monotonic();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);assert torch.cuda.is_available();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    controls={**target_check(),**jacobian_check()}
    with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':0,'metrics':controls})+'\n')
    d=Path('sim/n24/data');raw=(d/'panel.json').read_bytes();source_hash=hashlib.sha256(raw).hexdigest();bundle=json.loads(raw);rows=bundle['panel'];assert not bundle['failures'];assert 18<=sum(r['stratum']=='cyclic' for r in rows)<=50
    data=np.load(d/'features_rev74.npz',allow_pickle=False);assert list(data['ids'])==[r['id'] for r in rows] and list(data['judges'])==[r['judge'] for r in rows]
    if args.check:
        results=[];setup_times=[]
        for alg in ['ipo','dpo']:
            begin=time.monotonic();values=setup(rows,data['features'],alg);setup_times.append(time.monotonic()-begin)
            for sampler in ['onpolicy','average']:
                args.algorithm=alg;args.sampling=sampler;child=out/(alg+'-'+sampler);child.mkdir(exist_ok=True);results.append(experiment(args,child,values,rows,source_hash))
                with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':len(results)/4,'metrics':{'completed_full_loop_checks':len(results)}})+'\n')
        estimate=max(results[i]['metrics']['projected_loop_seconds']+setup_times[i//2] for i in range(4));metrics={**controls,'feasibility_pass':int(estimate<1050),'projected_max_arm_seconds':estimate,'panel_size':len(rows),'cyclic_prompts':bundle['cyclic_count'],'neural_tabular_label_agreement':None,'label_agreement':None}
        result={'metrics':metrics,'state':{'setup_seconds':setup_times,'source_hash':source_hash,'checks':[r['metrics'] for r in results]},'cost':(time.monotonic()-start)/3600,'tracking_url':results[-1]['tracking_url']};(out/'result.json').write_text(json.dumps(result,indent=2))
        if estimate>=1050:raise RuntimeError('Full-loop feasibility exceeds the 20-minute arm limit')
    else:
        values=setup(rows,data['features'],args.algorithm,args.control);result=experiment(args,out,values,rows,source_hash);result['metrics'].update(controls);result['cost']=(time.monotonic()-start)/3600;(out/'result.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
