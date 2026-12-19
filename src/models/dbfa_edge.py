"""Frozen DBFA-Edge architecture definition."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

D=60
K=15

class Residual(nn.Module):
    def __init__(self, width, drop):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.body = nn.Sequential(nn.Linear(width,width), nn.SiLU(), nn.Dropout(drop),
                                  nn.Linear(width,width), nn.Dropout(drop))

    def forward(self, x):
        return x + self.body(self.norm(x))


class FeatureBlock(nn.Module):
    def __init__(self, width=48, drop=.10):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.a = nn.MultiheadAttention(width,4,dropout=drop,batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width,128),nn.GELU(),nn.Dropout(drop),
                                nn.Linear(128,width),nn.Dropout(drop))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        q = self.n1(x)
        x = x + self.drop(self.a(q,q,q,need_weights=False)[0])
        return x + self.ff(self.n2(x))


class BatchLinear(nn.Module):
    def __init__(self, in_dim, out_dim, members=8):
        super().__init__()
        self.linear = nn.Linear(in_dim,out_dim,bias=False)
        self.r = nn.Parameter(torch.empty(members,in_dim))
        self.s = nn.Parameter(torch.empty(members,out_dim))
        self.b = nn.Parameter(torch.zeros(members,out_dim))
        nn.init.normal_(self.r,1,.05)
        nn.init.normal_(self.s,1,.05)

    def forward(self,x):
        return self.linear(x.unsqueeze(1)*self.r)*self.s+self.b


class DBFAEdge(nn.Module):
    def __init__(self, knots, decoder=False, ablation=""):
        super().__init__()
        self.register_buffer("knots",torch.as_tensor(knots,dtype=torch.float32).clone())
        self.ablation=ablation
        self.has_sae=ablation!="Ablation_3_NoSAE"
        self.has_plr=ablation!="Ablation_4_NoPLR"
        self.sae_enc = (nn.Sequential(nn.Linear(D,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.1),
                          Residual(256,.1),nn.Linear(256,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.1),
                          nn.Linear(128,32),nn.LayerNorm(32),nn.SiLU()) if self.has_sae else None)
        self.sae_dec = (nn.Sequential(nn.Linear(32,128),nn.LayerNorm(128),nn.SiLU(),
                        nn.Linear(128,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,D))
                        if self.has_sae and decoder else None)
        if self.has_plr:
            self.freq=nn.Parameter(torch.randn(D,16)*.25)
        self.embedding=nn.Sequential(nn.Linear(49 if self.has_plr else 17,48),nn.SiLU(),nn.Linear(48,48))
        self.identity=nn.Parameter(torch.randn(1,D,48)*.02)
        self.token_norm=nn.LayerNorm(48)
        self.blocks=nn.Sequential(FeatureBlock(),FeatureBlock())
        self.queries=nn.Linear(48,4,bias=False)
        width=224 if self.has_sae else 192
        self.gate=nn.Linear(width,width)
        self.rep=nn.Sequential(nn.Linear(width,224),nn.LayerNorm(224),nn.SiLU(),nn.Dropout(.1),Residual(224,.1))
        self.project=BatchLinear(224,160)
        self.rep_norm=nn.Sequential(nn.LayerNorm(160),nn.SiLU(),nn.Dropout(.1))
        self.spherical=ablation not in ("Ablation_1_StandardLinear","Ablation_2_NoSphericalCosine")
        if self.spherical:
            self.W=nn.Parameter(torch.empty(K,160))
            self.scale=nn.Parameter(torch.tensor(10.))
            nn.init.xavier_uniform_(self.W)
        else:
            self.linear_head=nn.Linear(160,K)
        self.apply(self.init_linear)

    @staticmethod
    def init_linear(layer):
        if isinstance(layer,nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self,x,details=False):
        v=x.float().unsqueeze(-1)
        low,high=self.knots[:,:-1].float(),self.knots[:,1:].float()
        gap=high-low
        ple=torch.where(gap>0,((v-low)/gap.clamp_min(1e-6)).clamp(0,1),0.0)
        parts=[v,ple]
        if self.has_plr:
            phase=2*math.pi*v*self.freq.float()
            parts.extend((phase.sin(),phase.cos()))
        token=self.blocks(self.token_norm(self.embedding(torch.cat(parts,dim=-1).to(x.dtype))+self.identity))
        weights=self.queries(token).transpose(1,2).float().softmax(dim=-1)
        pooled=(weights.to(token.dtype) @ token).flatten(1)
        sae=None if self.sae_enc is None else self.sae_enc(x)
        features=pooled if sae is None else torch.cat((sae,pooled),dim=1)
        rep=self.rep_norm(self.project(self.rep(features*self.gate(features).sigmoid())))
        if self.spherical:
            with torch.autocast(device_type=x.device.type,enabled=False):
                native=self.scale.float().clamp(4,20)*F.linear(
                    F.normalize(rep.float(),dim=-1),F.normalize(self.W.float(),dim=-1))
        else:
            native=self.linear_head(rep).float()
        logits=(native if self.ablation=="Ablation_1_StandardLinear" else
                native/(.08*native.norm(dim=-1,keepdim=True).clamp_min(1e-6)))
        if details:
            rec=None if self.sae_dec is None else self.sae_dec(sae).float()
            return logits,rec,weights.mean(dim=1),native.norm(dim=-1).amax(dim=1)
        return logits.mean(dim=1)


class FlowGate(nn.Module):
    def __init__(self,alpha):
        super().__init__()
        self.register_buffer("alpha",torch.as_tensor(alpha,dtype=torch.float32).clone())
        self.net=nn.Sequential(nn.Linear(4*K+8,64),nn.SiLU(),nn.Dropout(.25),nn.Linear(64,4*K))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,weights=False):
        entropy=-(x.exp()*x).sum(-1)
        top=x.topk(2,dim=-1).values
        margin=top[...,0]-top[...,1]
        residual=1.5*self.net(torch.cat((x.flatten(1),entropy,margin),dim=1)).reshape(-1,4,K).tanh()
        logits_w=self.alpha[None,:,None]+residual
        if weights:
            return logits_w.softmax(dim=1)
        log_mix=F.log_softmax(logits_w,dim=1)
        return F.log_softmax(torch.logsumexp(log_mix+x,dim=1),dim=-1)


