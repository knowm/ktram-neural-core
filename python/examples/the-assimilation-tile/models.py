"""The thirteen models of the chapter behind one interface.

An adapter loads the pretrained model in float32, names the weight matrices of each layer, supplies
the calibration, hold and teaching inputs, and scores the whole model against its own original:
the KL divergence of the output distribution and the top-1 agreement.

Language models use WikiText-2: training text for calibration and teaching, and 48 validation
windows of 256 tokens for the score, from position 16 on. Image models use Imagenette: training
images for calibration and teaching, and 512 validation images for the score. The digital core
(attention, normalization, activations, Mamba's scan) runs in floating point as the original does.
"""
import math
import pathlib
import tarfile
import urllib.request

import torch
import torch.nn as nn

from modules import ConvAsLinear, DepthwiseAsLinear, get_module, set_module

ROW, VAL_LEN, N_VAL, SCORE_FROM = 1024, 256, 48, 16
IMAGENETTE = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"


def frozen(model, dev):
    model.eval().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def divergence(base, new):
    """Summed KL(base || new) and summed top-1 agreement of two logit tensors."""
    lpb = torch.log_softmax(base, -1)
    kl = (lpb.exp() * (lpb - torch.log_softmax(new, -1))).sum(-1)
    return kl.sum().item(), (base.argmax(-1) == new.argmax(-1)).float().sum().item(), kl.numel()


# ---------------- language models ----------------

class LanguageModel:
    kind = "lm"
    layers_path, body_path = "model.layers", "model"
    names = {}                                          # module name -> short matrix name; default = the last part
    rows = dict(calib=(0, 8), hold=(64, 8), teach=(72, 4))    # first row, rows per forward pass

    def __init__(self, hf_id, dev, data_dir, n_val=N_VAL):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        self.model = self._load(AutoModelForCausalLM, hf_id)
        frozen(self.model, dev)
        self.prepare()
        self.text = self._windows("train", ROW, data_dir)
        self.val = self._windows("validation", VAL_LEN, data_dir)[:n_val]
        # A tokenizer that adds a beginning-of-sequence token by default gets it at position 0 of every window.
        first = self.tok("hello", return_tensors="pt").input_ids[0, 0].item()
        if self.tok.bos_token_id is not None and first == self.tok.bos_token_id:
            self.text, self.val = self.text.clone(), self.val.clone()
            self.text[:, 0] = self.val[:, 0] = first

    @staticmethod
    def _load(cls, hf_id):
        for kw in (dict(attn_implementation="eager", dtype=torch.float32),
                   dict(attn_implementation="eager", torch_dtype=torch.float32),
                   dict(dtype=torch.float32), dict(torch_dtype=torch.float32)):
            try:
                return cls.from_pretrained(hf_id, **kw)
            except (TypeError, ValueError):          # an older or newer transformers, or no eager attention
                continue
        raise RuntimeError(f"cannot load {hf_id}")

    def prepare(self):
        """Turn the layers' weights into plain nn.Linear matrices where they are not already."""

    def _windows(self, split, length, data_dir):
        path = pathlib.Path(data_dir) / f"ids-{split}-{length}.pt"
        if path.exists():
            return torch.load(path)
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        ids = self.tok("\n\n".join(t for t in ds["text"] if t.strip()), return_tensors="pt",
                       add_special_tokens=False).input_ids[0]
        ids = ids[:len(ids) // length * length].view(-1, length).clone()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ids, path)
        return ids

    def is_target(self, module):
        return isinstance(module, nn.Linear)

    def matrices(self, layer):
        """{short name: module path} of every weight matrix in a layer."""
        base = f"{self.layers_path}.{layer}"
        return {self.names.get(n, n.split(".")[-1]): f"{base}.{n}"
                for n, m in get_module(self.model, base).named_modules() if self.is_target(m)}

    def batches(self, which, n):
        start, size = self.rows[which]
        idx = torch.arange(start, start + n) % len(self.text)
        for i in idx.split(size):
            yield self.text[i].to(self.dev)

    def select(self, x, teach=False):
        """Rows [N, F] from a module's input or output [B, T, F]. Teaching uses every position but
        the first; calibration and hold use every second position from 2 on."""
        x = x[:, 1:] if teach else x[:, 2::2]
        return x.reshape(-1, x.shape[-1]).float()

    @torch.no_grad()
    def run(self, batch):
        """A forward pass without the output head, for collecting inputs."""
        get_module(self.model, self.body_path)(batch, use_cache=False)

    @torch.no_grad()
    def remember(self):
        """Store the original model's outputs on the validation windows."""
        self.base = [self.model(x.to(self.dev), use_cache=False).logits[:, SCORE_FROM:].float().cpu()
                     for x in self.val.split(8)]

    @torch.no_grad()
    def score(self):
        kl = top = nll = n = 0
        for x, base in zip(self.val.split(8), self.base):
            x = x.to(self.dev)
            new = self.model(x, use_cache=False).logits.float()
            nll -= torch.log_softmax(new[:, :-1], -1).gather(-1, x[:, 1:, None]).sum().item()
            k, t, c = divergence(base.to(self.dev), new[:, SCORE_FROM:])
            kl, top, n = kl + k, top + t, n + c
        return dict(kl=kl / n, top1=top / n, perplexity=math.exp(nll / (self.val.numel() - len(self.val))))


class BitNet(LanguageModel):
    """The reference is BitNet's inference format: ternary weights with one scale per matrix, and each
    matrix's input rounded to 8 bits per token. The checkpoint holds full-precision weights and
    quantizes them at every forward pass; here that is done once, and the ternary matrix is the
    target."""

    class RoundedInput(nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin

        def forward(self, x):
            s = x.abs().amax(-1, keepdim=True).clamp(min=1e-5) / 127.0
            return self.lin((x / s).round().clamp(-128, 127) * s)

    def prepare(self):
        from transformers.integrations.bitnet import AutoBitLinear, WeightQuant
        for layer in self.model.model.layers:
            for name, m in list(layer.named_modules()):
                if not isinstance(m, AutoBitLinear):
                    continue
                lin = nn.Linear(m.in_features, m.out_features, bias=m.bias is not None).to(m.weight.device)
                with torch.no_grad():
                    lin.weight.copy_(WeightQuant.apply(m.weight) if m.online_quant else m.weight * m.weight_scale)
                    if m.bias is not None:
                        lin.bias.copy_(m.bias)
                new = self.RoundedInput(lin)
                set_module(layer, name, new if m.rms_norm is None else nn.Sequential(m.rms_norm, new))

    def is_target(self, module):
        return isinstance(module, self.RoundedInput)

    def matrices(self, layer):
        return {n: f"{p}.lin" for n, p in super().matrices(layer).items()}


class GPT2(LanguageModel):
    layers_path, body_path = "transformer.h", "transformer"
    names = {"attn.c_attn": "qkv", "attn.c_proj": "o_proj", "mlp.c_fc": "up", "mlp.c_proj": "down"}

    def prepare(self):
        """Hugging Face stores GPT-2's weights transposed, as Conv1D."""
        from transformers.pytorch_utils import Conv1D
        for layer in self.model.transformer.h:
            for name, m in list(layer.named_modules()):
                if isinstance(m, Conv1D):
                    lin = nn.Linear(*m.weight.shape, bias=m.bias is not None).to(m.weight.device)
                    with torch.no_grad():
                        lin.weight.copy_(m.weight.T)
                        if m.bias is not None:
                            lin.bias.copy_(m.bias)
                    set_module(layer, name, lin)


class Pythia(LanguageModel):
    layers_path, body_path = "gpt_neox.layers", "gpt_neox"
    names = {"attention.query_key_value": "qkv", "attention.dense": "o_proj", "mlp.dense_h_to_4h": "up",
             "mlp.dense_4h_to_h": "down"}


class Mamba(LanguageModel):
    layers_path, body_path = "backbone.layers", "backbone"


# ---------------- image models ----------------

def imagenette(data_dir, split, n, mean, std, seed, size=224):
    """n images, resized, centre-cropped and normalized. The labels are not used."""
    import torchvision.transforms as tv
    from torchvision.datasets import ImageFolder
    data_dir = pathlib.Path(data_dir)
    root = data_dir / "imagenette2-160"
    if not root.is_dir():
        data_dir.mkdir(parents=True, exist_ok=True)
        tgz = data_dir / "imagenette2-160.tgz"
        if not tgz.exists():
            urllib.request.urlretrieve(IMAGENETTE, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(data_dir, filter="data")
    ds = ImageFolder(root / split)
    pick = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    tf = tv.Compose([tv.Resize(size), tv.CenterCrop(size), tv.ToTensor(), tv.Normalize(mean, std)])
    return torch.stack([tf(ds[i][0].convert("RGB")) for i in pick])


class ImageModel:
    kind = "image"
    starts = dict(calib=0, hold=256, teach=288)        # 256 calibration, 32 hold and 2,048 teaching images
    batch, pixel_stride = 64, 4
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, dev, data_dir, n_val=512):
        self.dev = dev
        self.model = frozen(self.load(), dev)
        self.train = imagenette(data_dir, "train", 2336, self.mean, self.std, seed=0)
        self.val = imagenette(data_dir, "val", n_val, self.mean, self.std, seed=1)

    def as_matrices(self, model, blocks):
        """Run every convolution of the blocks as a matrix over image patches."""
        self.blocks = blocks
        for path in blocks:
            block = get_module(model, path)
            for name, m in list(block.named_modules()):
                if isinstance(m, nn.Conv2d):
                    set_module(block, name, (DepthwiseAsLinear if m.groups > 1 else ConvAsLinear)(m))
        return model

    def batches(self, which, n):
        a = self.starts[which]
        for x in self.train[a:a + n].split(self.batch):
            yield x.to(self.dev)

    def select(self, x, teach=False):
        """Rows [N, F]: every token of a transformer; for a convolution every patch in teaching and
        every fourth patch in calibration."""
        if x.dim() == 3:
            return x.reshape(-1, x.shape[-1]).float()
        return (x if teach else x[::self.pixel_stride]).float()

    def logits(self, x):
        out = self.model(x.to(self.dev))
        return (out.logits if hasattr(out, "logits") else out).float()

    @torch.no_grad()
    def run(self, batch):
        self.model(batch)

    @torch.no_grad()
    def remember(self):
        self.base = [self.logits(x).cpu() for x in self.val.split(self.batch)]

    @torch.no_grad()
    def score(self):
        kl = top = n = 0
        for x, base in zip(self.val.split(self.batch), self.base):
            k, t, c = divergence(base.to(self.dev), self.logits(x))
            kl, top, n = kl + k, top + t, n + c
        return dict(kl=kl / n, top1=top / n)


class ViT(ImageModel):
    batch = 32
    mean = std = (0.5, 0.5, 0.5)
    names = {"attention.attention.query": "query", "attention.attention.key": "key", "attention.attention.value": "value",
             "attention.output.dense": "o", "intermediate.dense": "up", "output.dense": "down"}

    def load(self):
        from transformers import ViTForImageClassification
        return ViTForImageClassification.from_pretrained("google/vit-base-patch16-224", torch_dtype=torch.float32)

    def matrices(self, layer):
        base = f"vit.encoder.layer.{layer}"
        return {self.names[n]: f"{base}.{n}" for n, m in get_module(self.model, base).named_modules()
                if isinstance(m, nn.Linear)}


class ResNet18(ImageModel):
    """The "layers" are the eight residual blocks."""

    def load(self):
        import torchvision
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        return self.as_matrices(model, [f"layer{i}.{j}" for i in range(1, 5) for j in range(2)])

    def matrices(self, layer):
        base = self.blocks[layer]
        return {n.replace(".lin", "").replace("downsample.0", "down"): f"{base}.{n}"
                for n, m in get_module(self.model, base).named_modules() if isinstance(m, nn.Linear)}


class MobileNetV2(ImageModel):
    """The "layers" are the 17 inverted-residual blocks, features.1 to features.17, counted from 0.
    Each has an expand, a depthwise and a project convolution; the first block has no expand."""

    def load(self):
        import torchvision
        model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
        return self.as_matrices(model, [f"features.{i}" for i in range(1, 18)])

    def matrices(self, layer):
        base = self.blocks[layer]
        paths = [f"{base}.{n}" for n, m in get_module(self.model, base).named_modules() if isinstance(m, nn.Linear)]
        return dict(zip(("expand", "dw", "project")[-len(paths):], paths))


# ---------------- registry ----------------

MODELS = {
    "qwen3-0.6b": (LanguageModel, "Qwen/Qwen3-0.6B"),
    "qwen3-1.7b": (LanguageModel, "Qwen/Qwen3-1.7B"),
    "llama-3.2-1b": (LanguageModel, "unsloth/Llama-3.2-1B"),
    "smollm2-360m": (LanguageModel, "HuggingFaceTB/SmolLM2-360M"),
    "olmo-2-1b": (LanguageModel, "allenai/OLMo-2-0425-1B"),
    "pythia-1b": (Pythia, "EleutherAI/pythia-1b"),
    "gpt2-medium": (GPT2, "openai-community/gpt2-medium"),
    "lfm2-350m": (LanguageModel, "LiquidAI/LFM2-350M"),
    "bitnet-2b": (BitNet, "microsoft/bitnet-b1.58-2B-4T-bf16"),
    "mamba-130m": (Mamba, "state-spaces/mamba-130m-hf"),
    "vit-b16": (ViT, None),
    "resnet18": (ResNet18, None),
    "mobilenetv2": (MobileNetV2, None),
}


def load(key, dev, data_dir, n_val=None):
    cls, hf_id = MODELS[key]
    kw = {} if n_val is None else dict(n_val=n_val)
    return cls(hf_id, dev, data_dir, **kw) if hf_id else cls(dev, data_dir, **kw)
