import inspect,textwrap
from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
cls=mod.Qwen3_5ForConditionalGeneration
src=textwrap.dedent(inspect.getsource(cls.forward))
i=src.index('    logits = self.lm_head(')
j=src.index('    return Qwen3_5CausalLMOutputWithPast(',i)
src=src[:i]+'''    if labels is None:
        logits=self.lm_head(hidden_states[:,slice_indices,:])
        loss=None
    else:
        from torch.utils.checkpoint import checkpoint
        h=hidden_states[:,slice_indices,:]
        y=kwargs.get("shift_labels")
        if y is None:
            y=torch.nn.functional.pad(labels,(0,1),value=-100)[...,1:]
        assert h.shape[:2]==y.shape
        def ce(x,target):
            return torch.nn.functional.cross_entropy(self.lm_head(x).float().flatten(0,1),target.reshape(-1),reduction="sum",ignore_index=-100)
        denom=kwargs.get("num_items_in_batch")
        if denom is None: denom=(y!=-100).sum()
        loss=sum(checkpoint(ce,x,t,use_reentrant=False) for x,t in zip(h.split(256,1),y.split(256,1)))/denom
        logits=None

'''+src[j:]
ns=dict(vars(mod))
ns["auto_docstring"]=lambda f:f
exec('from __future__ import annotations\n'+src,ns)
cls.forward=ns['forward']
print('ELM chunked CE active',flush=True)
