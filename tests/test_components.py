import math
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.embeddings import sinusoidal_positional_encoding, LearnablePositionalEmbedding, collate_fn, TokenEmbeddingPipeline
from modules.attention import scaled_dot_product_attention, MultiHeadAttention
from modules.transformer import TransformerEncoderBlock, TransformerEncoder
from modules.vit import PatchEmbedding
from bonus.b1_drift.drift_metrics import mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance
from bonus.b1_drift.embeddings_extractor import extract_embeddings
from bonus.b1_drift.drift_detector import DriftDetector


torch.set_num_threads(1)

def test_bpe_roundtrip_merges_and_errors():
    t=BPETokenizer()
    with pytest.raises(RuntimeError): t.encode('aa')
    with pytest.raises(ValueError): t.fit(['aa'],0)
    t.fit(['aa aa ab'],5)
    assert t.encode('aa ab')==[3,4]
    assert t.decode(t.encode('  aa   ab '))=='aa ab'
    v=t.vocab;v.clear();assert t.vocab
    with pytest.raises(KeyError): t.encode('z')
    with pytest.raises(KeyError): t.decode([1000])
    t.fit(['hello there world'],100)
    assert t.decode(t.encode('world hello there'))=='world hello there'

def test_smiles():
    t=SmilesTokenizer()
    assert t.tokenize('BrC[C@@H](Cl)[nH]')==['Br','C','[C@@H]','(','Cl',')','[nH]']
    t.fit(['BrC[C@@H](Cl)[nH]','CC(=O)[O-]'])
    assert list(t.vocab)[:4]==t.SPECIAL_TOKENS
    assert list(t.vocab)[4:]==sorted(list(t.vocab)[4:])
    for s in ['BrC[C@@H](Cl)[nH]','CC(=O)[O-]']:
        assert t.decode(t.encode(s))==s
    assert t.encode('I',False)==[1]
    assert t.decode([1000,0,1,2,3])==''
    assert t.decode([0,1],False)=='<pad><unk>'

@pytest.mark.parametrize('d',[1,3,8,17])
def test_sinusoidal_formula(d):
    pe=sinusoidal_positional_encoding(7,d)
    expected=torch.tensor([[math.sin(p/10000**(2*(i//2)/d)) if i%2==0 else math.cos(p/10000**(2*(i//2)/d)) for i in range(d)] for p in range(7)])
    torch.testing.assert_close(pe,expected,rtol=1e-5,atol=1e-6)
    assert not pe.requires_grad

def test_padding_and_embedding():
    ids,mask=collate_fn([[0,2],[],[3]],pad_id=9)
    assert ids.tolist()==[[0,2],[9,9],[3,9]]
    assert mask.tolist()==[[True,True],[False,False],[True,False]]
    assert collate_fn([[],[]])[0].shape==(2,0)
    with pytest.raises(ValueError): collate_fn([])
    for kind in ['sinusoidal','learnable']:
        m=TokenEmbeddingPipeline(20,7,8,pos_encoding=kind,dropout=0)
        out=m(ids.clamp_max(19))
        assert out.shape==(3,2,7)
        out.square().sum().backward()
        assert m.token_embedding.weight.grad is not None
        with pytest.raises(ValueError):m(torch.ones(1,9,dtype=torch.long))
    learned=LearnablePositionalEmbedding(5,3)
    learned(torch.zeros(2,2,3)).sum().backward()
    assert next(learned.parameters()).grad.abs().sum()>0
    with pytest.raises(ValueError): learned(torch.zeros(1,6,3))

@pytest.mark.parametrize('leading',[(),(2,),(2,3)])
def test_attention_against_pytorch(leading):
    torch.manual_seed(8)
    q=torch.randn(*leading,4,5,requires_grad=True)
    k=torch.randn(*leading,6,5,requires_grad=True)
    v=torch.randn(*leading,6,7,requires_grad=True)
    mask=torch.tensor([True,False,True,True,False,False]).expand(*leading,1,6)
    out,w=scaled_dot_product_attention(q,k,v,mask)
    expected=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    torch.testing.assert_close(out,expected)
    assert torch.all(w[...,1]==0)
    torch.testing.assert_close(w.sum(-1),torch.ones_like(w.sum(-1)))
    out.square().sum().backward()
    assert all(x.grad is not None and x.grad.isfinite().all() for x in [q,k,v])
    out,w=scaled_dot_product_attention(q,k,v,torch.zeros_like(mask))
    assert out.eq(0).all() and w.eq(0).all()

@pytest.mark.parametrize('heads',[1,2,4])
def test_multihead_against_pytorch(heads):
    torch.manual_seed(3)
    m=MultiHeadAttention(12,heads)
    ref=nn.MultiheadAttention(12,heads,batch_first=True,dropout=0)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([m.w_q.weight,m.w_k.weight,m.w_v.weight]))
        ref.in_proj_bias.copy_(torch.cat([m.w_q.bias,m.w_k.bias,m.w_v.bias]))
        ref.out_proj.load_state_dict(m.w_o.state_dict())
    q,k,v=torch.randn(2,3,12),torch.randn(2,5,12),torch.randn(2,5,12)
    allowed=torch.tensor([[True,True,False,False,False],[True,True,True,False,False]])
    expected,_=ref(q,k,v,key_padding_mask=~allowed,need_weights=False)
    torch.testing.assert_close(m(q,k,v,allowed.unsqueeze(1)),expected,atol=1e-6,rtol=1e-5)
    assert sum(p.numel() for p in m.parameters())==4*12*12+4*12

def test_encoder_block_against_pytorch_and_residual():
    torch.manual_seed(4)
    m=TransformerEncoderBlock(12,3,23,0)
    ref=nn.TransformerEncoderLayer(12,3,23,dropout=0,activation='gelu',batch_first=True,norm_first=True)
    with torch.no_grad():
        ref.self_attn.in_proj_weight.copy_(torch.cat([m.self_attn.w_q.weight,m.self_attn.w_k.weight,m.self_attn.w_v.weight]))
        ref.self_attn.in_proj_bias.copy_(torch.cat([m.self_attn.w_q.bias,m.self_attn.w_k.bias,m.self_attn.w_v.bias]))
        ref.self_attn.out_proj.load_state_dict(m.self_attn.w_o.state_dict())
        for name in ['norm1','norm2','linear1','linear2']:getattr(ref,name).load_state_dict(getattr(m,name).state_dict())
    x=torch.randn(2,5,12,requires_grad=True)
    torch.testing.assert_close(m(x),ref(x),atol=1e-6,rtol=1e-5)
    m(x).square().sum().backward()
    assert all(p.grad is not None for p in m.parameters())
    with torch.no_grad():
        for p in m.parameters():p.zero_()
    torch.testing.assert_close(m(x),x)

def test_encoder_and_pooling_padding_invariance():
    torch.manual_seed(11)
    m=TransformerEncoder(20,12,3,23,2,12,dropout=.2)
    a=torch.tensor([[1,2,3]])
    b=torch.tensor([[1,2,3,0,0,0]])
    ma,mb=a.ne(0),b.ne(0)
    for strategy in ['mean','cls']:
        out=extract_embeddings(m,a,ma,strategy)
        torch.testing.assert_close(out,extract_embeddings(m,b,mb,strategy),atol=1e-6,rtol=1e-5)
        assert m.training and not out.requires_grad
    empty=extract_embeddings(m,torch.zeros(2,4,dtype=torch.long),torch.zeros(2,4,dtype=torch.bool))
    assert empty.eq(0).all()
    with patch.object(m,'forward',side_effect=RuntimeError('test')):
        with pytest.raises(RuntimeError):extract_embeddings(m,a,ma)
    assert m.training

def test_patch_projection_against_unfold():
    m=PatchEmbedding(3,4,7)
    x=torch.randn(2,3,8,12)
    patches=F.unfold(x,kernel_size=4,stride=4).transpose(1,2)
    expected=F.linear(patches,m.proj.weight.flatten(1),m.proj.bias)
    torch.testing.assert_close(m(x),expected)
    with pytest.raises(ValueError,match='9'):m(torch.randn(1,3,9,12))

def test_drift_metrics_against_direct_formulas():
    torch.manual_seed(0)
    x=torch.randn(7,3,dtype=torch.float64)
    y=torch.randn(11,3,dtype=torch.float64)+2
    kernel=lambda a,b:torch.exp(-.4*((a[:,None]-b[None,:])**2).sum(-1)).mean()
    torch.testing.assert_close(mmd_rbf(x,y,.4),kernel(x,x)-2*kernel(x,y)+kernel(y,y))
    assert abs(mmd_rbf(x,x).item())<1e-12
    assert mmd_rbf(torch.ones(2,3),torch.ones(4,3)).item()==0
    expected=1-F.cosine_similarity(x.mean(0),y.mean(0),dim=0,eps=1e-12)
    torch.testing.assert_close(cosine_centroid_distance(x,y),expected)
    state=torch.random.get_rng_state()
    sw=sliced_wasserstein_distance(x,y,30,seed=8)
    assert torch.equal(state,torch.random.get_rng_state())
    torch.testing.assert_close(sw,sliced_wasserstein_distance(y,x,30,seed=8))
    assert sliced_wasserstein_distance(x,x,seed=8).item()==0
    # В 1D случайное направление меняет только знак, W1 остаётся 2.
    torch.testing.assert_close(sliced_wasserstein_distance(torch.tensor([[0.],[2.]]),torch.tensor([[2.],[4.]]),seed=9),torch.tensor(2.))
    for metric in [mmd_rbf,cosine_centroid_distance,sliced_wasserstein_distance]:
        for invalid in [torch.empty(0,3),torch.randn(2,4),torch.randn(3)]:
            with pytest.raises(ValueError):metric(x,invalid)

def test_detector_window_indices_threshold_and_refit():
    ref=torch.zeros(12,2)
    stream=torch.cat([torch.zeros(6,2),torch.ones(6,2)*5])
    detector=DriftDetector('swd',window_size=3,threshold=1,step=2,metric_kwargs={'seed':2})
    with pytest.raises(RuntimeError):detector.detect(stream)
    detector.fit(ref)
    out=detector.detect(stream)
    distances=[detector._compute_distance(stream[i:i+3],ref) for i in range(0,10,2)]
    assert out['distances']==distances
    assert out['drift_index']==next(i for i,d in zip(range(0,10,2),distances) if d>1)
    assert detector.detect(torch.zeros(2,2))['distances']==[]
    adaptive=DriftDetector('mmd',window_size=3)
    adaptive.fit(ref)
    assert adaptive._fitted_threshold==0
    assert not adaptive.detect(ref)['drift_detected']
    assert adaptive.detect(stream)['drift_detected']
    with pytest.raises(ValueError):adaptive.fit(torch.zeros(5,2))

def test_training_contract_with_tiny_data():
    from torch.utils.data import DataLoader,TensorDataset
    from scripts.train_vit import train
    torch.manual_seed(1)
    x=torch.randn(17,4); y=(x[:,0]>0).long()
    loader=DataLoader(TensorDataset(x,y),batch_size=5)
    model=nn.Sequential(nn.Linear(4,5),nn.GELU(),nn.Linear(5,2))
    for p in model[0].parameters():p.requires_grad=False
    frozen=model[0].weight.detach().clone()
    h=train(model,loader,loader,epochs=3,lr=.05,device='cpu')
    assert set(h)=={'train_loss','val_loss','val_acc'}
    assert all(len(v)==3 and torch.tensor(v).isfinite().all() for v in h.values())
    torch.testing.assert_close(model[0].weight,frozen)
    assert h['train_loss'][-1]<h['train_loss'][0]

def test_plot_exports_without_window_system(tmp_path):
    import numpy as np
    from scripts.train_vit import save_loss_curve,save_confusion_matrix
    save_loss_curve({'train_loss':[1.,.5],'val_loss':[1.1,.6],'val_acc':[.6,.8]},tmp_path/'loss.png')
    save_confusion_matrix(np.array([0,1,1]),np.array([0,0,1]),['a','b'],tmp_path/'confusion.png')
    for path in [tmp_path/'loss.png',tmp_path/'confusion.png']:
        assert path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
