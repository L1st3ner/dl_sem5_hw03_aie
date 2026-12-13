import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.embeddings import sinusoidal_positional_encoding, LearnablePositionalEmbedding, TokenEmbeddingPipeline
from modules.attention import MultiHeadAttention
from modules.transformer import TransformerEncoder, TransformerEncoderBlock
from bonus.b1_drift.drift_metrics import mmd_rbf, sliced_wasserstein_distance
from bonus.b1_drift.embeddings_extractor import extract_embeddings
from bonus.b1_drift.drift_detector import DriftDetector

torch.set_num_threads(1)

@pytest.mark.parametrize('cls',[BPETokenizer,SmilesTokenizer])
@pytest.mark.parametrize('method,arg',[('encode','CC'),('decode',[])])
def test_unfitted_tokenizer(cls,method,arg):
    with pytest.raises(RuntimeError):getattr(cls(),method)(arg)

def test_smiles_vocab_is_copy_and_refit_resets_it():
    t=SmilesTokenizer();t.fit(['BrCl'])
    v=t.vocab;v['bad']=99
    assert 'bad' not in t.vocab
    t.fit(['N'])
    assert set(t.vocab)==set(t.SPECIAL_TOKENS+['N'])
    assert t.vocab_size==5
    assert t.encode('N',False)==[4]
    assert t.decode([2,4,3],False)=='<bos>N<eos>'

@pytest.mark.parametrize('dimensions',[(0,3),(3,0),(-1,4),(2,-2)])
@pytest.mark.parametrize('factory',[sinusoidal_positional_encoding,LearnablePositionalEmbedding])
def test_invalid_position_dimensions(factory,dimensions):
    with pytest.raises(ValueError):factory(*dimensions)

@pytest.mark.parametrize('kind',['sinusoidal','learnable'])
def test_embedding_operation_order_and_buffer(kind):
    m=TokenEmbeddingPipeline(7,5,6,pos_encoding=kind,dropout=0,layer_norm=False)
    ids=torch.tensor([[1,2,0]])
    expected=m.token_embedding(ids)*math.sqrt(5)
    if kind=='sinusoidal':
        expected=expected+sinusoidal_positional_encoding(6,5)[:3]
        assert 'pe' in dict(m.named_buffers()) and 'pe' not in m.state_dict()
    else:
        expected=m.pos_embedding(expected)
        assert sum(p.numel() for p in m.pos_embedding.parameters())==30
    assert isinstance(m.norm,nn.Identity)
    torch.testing.assert_close(m(ids),expected)
    m(ids).sum().backward()
    assert m.token_embedding.weight.grad[0].eq(0).all()

def test_embedding_invalid_mode():
    with pytest.raises(ValueError):TokenEmbeddingPipeline(7,4,6,pos_encoding='bad')

@pytest.mark.parametrize('d,heads',[(7,2),(8,3),(0,1),(8,0)])
def test_invalid_multihead_dimensions(d,heads):
    with pytest.raises(ValueError):MultiHeadAttention(d,heads)

@pytest.mark.parametrize('layers',[0,1,3])
def test_encoder_stack_and_parameter_count(layers):
    vocab,d,heads,ff=13,8,2,19
    m=TransformerEncoder(vocab,d,heads,ff,layers,11,dropout=0)
    assert len(m.layers)==layers
    # Embedding + входная LN, N*(attention+FFN+две LN), финальная LN.
    block_params=4*d*d+4*d+2*d*ff+ff+d+4*d
    expected=vocab*d+2*d+layers*block_params+2*d
    assert sum(p.numel() for p in m.parameters())==expected
    assert m(torch.ones(2,4,dtype=torch.long)).shape==(2,4,d)
    if layers:
        block=m.layers[0]
        assert len([x for x in block.modules() if isinstance(x,nn.Dropout)])==3

def test_masked_tokens_cannot_change_real_token_outputs():
    torch.manual_seed(0)
    m=TransformerEncoder(20,8,2,17,2,8,dropout=0).eval()
    a=torch.tensor([[1,2,3,0,0]])
    b=torch.tensor([[1,2,3,7,9]])
    mask=torch.tensor([[True,True,True,False,False]])
    torch.testing.assert_close(m(a,mask)[:,:3],m(b,mask)[:,:3])
    assert not torch.allclose(m(a,mask)[:,:3],m(b)[:,:3])

def test_mmd_median_includes_zero_pair_distances():
    # Верхний треугольник для [0,0,2]: [0,4,4], median=4, gamma=1/8.
    x=torch.tensor([[0.],[0.]],dtype=torch.float64)
    y=torch.tensor([[2.]],dtype=torch.float64)
    expected=torch.tensor(2-2*math.exp(-.5),dtype=torch.float64)
    torch.testing.assert_close(mmd_rbf(x,y),expected)

@pytest.mark.parametrize('left,right,expected',[
    ([0.,2.],[2.,3.,4.],2.),
    ([2.],[0.,2.,4.],4/3),
])
def test_swd_unequal_sample_quantiles(left,right,expected):
    x=torch.tensor(left,dtype=torch.float64).unsqueeze(1)
    y=torch.tensor(right,dtype=torch.float64).unsqueeze(1)
    torch.testing.assert_close(sliced_wasserstein_distance(x,y,17,123),torch.tensor(expected,dtype=torch.float64))

def test_swd_invalid_projection_count():
    with pytest.raises(ValueError):sliced_wasserstein_distance(torch.ones(2,3),torch.ones(2,3),0)

@pytest.mark.parametrize('mode',[True,False])
def test_extractor_restores_mode_on_success_and_failure(mode):
    m=TransformerEncoder(10,8,2,17,1,8,dropout=.2).train(mode)
    ids=torch.tensor([[1,2,0]])
    out=extract_embeddings(m,ids,ids.ne(0),'cls')
    assert not out.requires_grad and m.training is mode
    with patch.object(m,'forward',side_effect=RuntimeError('test')):
        with pytest.raises(RuntimeError):extract_embeddings(m,ids,ids.ne(0))
    assert m.training is mode
    with pytest.raises(ValueError):extract_embeddings(m,ids,ids.ne(0),'invalid')

def test_adaptive_threshold_with_known_window_distances():
    d=DriftDetector(window_size=2)
    d._compute_distance=lambda a,b:abs(float(a.mean()-b.mean()))
    ref=torch.tensor([[0.],[0.],[1.],[1.],[3.],[3.]])
    d.fit(ref)
    assert d._fitted_threshold==pytest.approx(2+3*math.sqrt(2/3))
    out=d.detect(torch.tensor([[0.],[0.],[6.],[6.]]))
    assert out['drift_index']==2 and len(out['distances'])==3

def test_detector_strict_boundary_and_invalid_inputs():
    d=DriftDetector(window_size=2,threshold=1.)
    d._compute_distance=lambda a,b:abs(float(a.mean()-b.mean()))
    d.fit(torch.zeros(2,1))
    assert not d.detect(torch.ones(2,1))['drift_detected']
    assert d.detect(torch.ones(3,1)*2)['drift_index']==0
    with pytest.raises(ValueError):d.detect(torch.ones(3,2))
    with pytest.raises(ValueError):d.detect(torch.ones(3))
    with pytest.raises(ValueError):d.fit(torch.zeros(1,1))
    adaptive=DriftDetector(window_size=2)
    with pytest.raises(ValueError):adaptive.fit(torch.zeros(3,1))

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA not available')
def test_bonus_metric_device_and_dtype():
    for dtype in [torch.float32,torch.float64]:
        x=torch.randn(5,3,device='cuda',dtype=dtype)
        y=torch.randn(7,3,device='cuda',dtype=dtype)
        for result in [mmd_rbf(x,y),sliced_wasserstein_distance(x,y,11,42)]:
            assert result.device==x.device and result.dtype==dtype and result.isfinite()
