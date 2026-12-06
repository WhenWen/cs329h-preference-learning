"""n16g judge: Qwen3.5 / Qwen3.8 ladder with the unchanged sim/n16 prompt, A/B readout and scoring.

Qwen3.5 checkpoints are Qwen3_5ForConditionalGeneration (dense) or Qwen3_5MoeForConditionalGeneration
(MoE): image-text models with a hybrid Gated-DeltaNet / attention text stack. They load natively in
transformers 5.24.1 (no remote code) through AutoModelForMultimodalLM; text-only input goes through the
same forward. No flash-linear-attention kernels are installed, so the Gated-DeltaNet layers use
transformers' pure-torch path (identical math, slower), on CPU and GPU alike.

Thinking off: the chat template is applied with enable_thinking=False. With that flag Qwen3.5's own
template ends the generation prompt with an EMPTY think block, '<|im_start|>assistant\n<think>\n\n</think>\n\n'
(its trained non-thinking format; no reasoning text is ever generated or inserted). P_ij is the softmax over
the next-token logits of 'A' and 'B' at that position. Qwen2.5 judges (the control) use their own
template unchanged, i.e. byte-identical prompts to n16/n16d.

Unlike n16f this class also runs on CPU (float32), for the small-judge fp32 reference copies.
"""
import inspect, json, subprocess
from pathlib import Path
from sim.n27 import hf_base as base

QWEN35_TYPES = ('qwen3_5', 'qwen3_5_moe')


class Judge(base.Judge):
    def __init__(self, name, backend='auto', threads=8, dtype='bfloat16'):
        import torch, transformers
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        self.torch = torch; torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        quota = Path('/sys/fs/cgroup/cpu.max'); allocated = threads
        if quota.exists():
            q, period = quota.read_text().split()
            if q != 'max':
                allocated = max(1, int(q) // int(period))
        threads = min(threads, allocated); torch.set_num_threads(threads)
        cpuinfo = Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
        self.cpu_model = next((l.split(':', 1)[1].strip() for l in cpuinfo.splitlines() if l.startswith('model name')), 'unknown')
        self.threads = threads
        meta = json.loads(Path('sim/n27/judges.json').read_text())[name]
        self.meta = meta; self.name = name
        if backend == 'auto':
            backend = 'cuda' if torch.cuda.is_available() else 'cpu'
        if backend not in ('cuda', 'cpu'):
            raise ValueError(f'n16g supports cuda or cpu, not {backend}')
        self.backend = backend
        common = dict(revision=meta['revision'], token=False, trust_remote_code=False)
        cfg = AutoConfig.from_pretrained(name, **common)
        native = cfg.model_type in CONFIG_MAPPING and not getattr(cfg, 'auto_map', None)
        if not native:
            raise RuntimeError(f'model_type {cfg.model_type} is not native in transformers {transformers.__version__}')
        self.kind = 'qwen35' if cfg.model_type in QWEN35_TYPES else 'causal'
        self.tokenizer = tok = AutoTokenizer.from_pretrained(name, **common)
        ab = [tok.encode(x, add_special_tokens=False) for x in ['A', 'B']]
        if any(len(x) != 1 for x in ab) or ab[0] == ab[1]:
            raise ValueError(f'A/B must be distinct single tokens: {ab}')
        self.ids = [x[0] for x in ab]
        if [tok.decode([i]) for i in self.ids] != ['A', 'B']:
            raise ValueError('A/B token decoding mismatch')
        tdtype = getattr(torch, dtype)
        kwargs = dict(common, dtype=tdtype, attn_implementation='sdpa', output_loading_info=True)
        if backend == 'cuda':
            kwargs['device_map'] = 'auto'
        if self.kind == 'qwen35':
            from transformers import AutoModelForMultimodalLM as Loader
        else:
            from transformers import AutoModelForCausalLM as Loader
        self.model, info = Loader.from_pretrained(name, **kwargs)
        self.model.eval()
        self.loading_info = {k: sorted(map(str, v))[:50] for k, v in info.items() if v}
        missing = list(info.get('missing_keys') or [])
        mismatched = list(info.get('mismatched_keys') or [])
        if missing or mismatched:
            raise RuntimeError(f'Unclean load: missing={missing[:20]} mismatched={mismatched[:20]}')
        dtypes = {}
        for p in self.model.parameters():
            dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
        if any(p.device.type == 'meta' for p in self.model.parameters()):
            raise RuntimeError('Parameters left on meta device')
        self.device = self.model.get_input_embeddings().weight.device
        tc = getattr(cfg, 'text_config', None) or cfg
        self.context_limit = int(getattr(tc, 'max_position_embeddings', None) or getattr(cfg, 'max_position_embeddings', None) or 32768)
        self.supports_keep = 'logits_to_keep' in inspect.signature(self.model.forward).parameters
        if not self.supports_keep:
            raise RuntimeError('forward has no logits_to_keep')
        try:
            smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            smi = f'nvidia-smi unavailable: {type(e).__name__}'
        fast = {}
        try:
            import importlib.util
            for mod in ('fla', 'causal_conv1d'):
                fast[mod] = importlib.util.find_spec(mod) is not None
        except Exception:  # noqa: BLE001
            pass
        self.prompt_meta = {
            'instruction': base.INSTRUCTION, 'chat_template': tok.chat_template, 'token_ids': self.ids,
            'context_limit': self.context_limit, 'dtype': dtype, 'backend': backend, 'revision': meta['revision'],
            'kind': self.kind, 'model_type': cfg.model_type, 'native_transformers_class': type(self.model).__name__,
            'trust_remote_code': False, 'transformers': transformers.__version__, 'torch': torch.__version__,
            'param_dtypes': dtypes, 'param_count': sum(dtypes.values()), 'loading_info': self.loading_info, 'nvidia_smi': smi,
            'enable_thinking': False if self.kind == 'qwen35' else None, 'fast_linear_attention_kernels': fast,
            'generation_prompt_tail': self.template_text('hi')[-48:],
            'cpu_model': self.cpu_model, 'threads': threads, 'cgroup_cpus': allocated,
        }
        print(json.dumps({k: v for k, v in self.prompt_meta.items() if k not in ('chat_template', 'instruction')}, default=str), flush=True)

    def template_text(self, content):
        msgs = [{'role': 'user', 'content': content}]
        if self.kind == 'qwen35':
            text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            # Thinking off means the prompt ends with the template's empty think block, never an open '<think>\n'.
            if not text.endswith('<think>\n\n</think>\n\n'):
                raise RuntimeError(f'unexpected Qwen3.5 non-thinking generation prompt tail: {text[-60:]!r}')
            return text
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def encode(self, item, a, b):
        ids = self.tokenizer.encode(self.template_text(base.render(item, a, b)), add_special_tokens=False)
        if len(ids) > self.context_limit:
            raise base.ContextOverflow(f'{len(ids)} > {self.context_limit}')
        return ids

    def diagnostics(self):
        """Greedy free generation (4 steps) after the bare thinking-off prompt on the 2+2 control:
        the first token should be 'A' (the correct answer) with high probability."""
        torch = self.torch; tok = self.tokenizer
        item = {'instruction': 'What is 2 + 2? Answer with the number.', 'responses': ['4', 'The answer is 999.']}
        ids = tok.encode(self.template_text(base.render(item, 0, 1)), add_special_tokens=False)
        steps = []
        with torch.no_grad():
            for _ in range(4):
                logits = self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=False, logits_to_keep=1).logits[0, -1].float()
                probs = torch.softmax(logits, -1)
                top = torch.topk(probs, 5)
                steps.append([[tok.decode([int(i)]), round(float(p), 5)] for p, i in zip(top.values, top.indices)])
                ids = ids + [int(top.indices[0])]
        return {'free_greedy_top5_per_step': steps, 'generation_prompt_tail': self.template_text('hi')[-48:]}
