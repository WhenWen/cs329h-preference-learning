"""Qualified HF scoring core from n16/n16i commit 514b9ffd; CPU path unchanged."""
import math, time
from sim.n27.data import INSTRUCTION, render
class ContextOverflow(ValueError):pass
class Judge:
    def score_ids(self,ids):
        torch=self.torch;t=time.time()
        if self.backend=='xla':
            # Padding to powers of two amortizes TPU compilation across pairs.
            size=min(self.context_limit,2**math.ceil(math.log2(len(ids))))
            pad=self.tokenizer.pad_token_id
            if pad is None:pad=self.tokenizer.eos_token_id
            mask=[0]*(size-len(ids))+[1]*len(ids)
            input_ids=[pad]*(size-len(ids))+ids
            batch={'input_ids':torch.tensor([input_ids],device=self.device),
                   'attention_mask':torch.tensor([mask],device=self.device),
                   'position_ids':torch.tensor([[0]*(size-len(ids))+list(range(len(ids)))],device=self.device)}
        else:batch={'input_ids':torch.tensor([ids],device=self.device),'attention_mask':torch.ones((1,len(ids)),dtype=torch.long,device=self.device)}
        with torch.inference_mode():
            if self.supports_keep:
                logits=self.model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1]
            else:
                # Use native backbone and only project the last hidden state.
                hidden=self.model.model(**batch,use_cache=False).last_hidden_state[:,-1:,:]
                logits=self.model.lm_head(hidden)[0,-1]
            if self.backend=='xla':self.xla.sync()
            logits=logits.detach().float().cpu().double()
            selected=logits[self.ids]
            prob=torch.softmax(selected,dim=0)
            logmass=torch.logsumexp(selected,dim=0)-torch.logsumexp(logits,dim=0)
        result={'p_a':prob[0].item(),'logit_a':selected[0].item(),'logit_b':selected[1].item(),'ab_mass':logmass.exp().item(),'tokens':len(ids),'seconds':time.time()-t}
        if not all(math.isfinite(v) for v in result.values()):raise ValueError('Nonfinite judge score')
        return result

    def control(self):
        item={'instruction':'What is 2 + 2? Answer with the number.', 'responses':['4','The answer is 999.']}
        a=self.score_ids(self.encode(item,0,1)); b=self.score_ids(self.encode(item,1,0))
        p=(a['p_a']+1-b['p_a'])/2
        return {'correct_response_probability':p,'correct_in_both_orders':float(a['p_a']>.5 and b['p_a']<.5),'first':a,'reverse':b}
