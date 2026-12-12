"""Use the pinned upstream backbone as an external dependency, without vendoring it."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
SOURCE_PIN='9ae83ca780006b135e77ffed6806a09ed654707f'
CHECKPOINT_SHA='131c67fb17fd23727487338df2260898248ed6c4c07f3838686237b0803aa346'

def load_model(device='mps'):
    upstream=ROOT/'sources/outformer-code'
    sys.path.insert(0,str(upstream))
    from pfns.transformer import TransformerModel
    from pfns import encoders, positional_encodings
    checkpoint=ROOT/'sources/outformer.ckpt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==CHECKPOINT_SHA
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict']
    encoder=encoders.get_normalized_uniform_encoder(encoders.Linear)(100,512)
    model=TransformerModel(encoder=encoder,ninp=512,nhead=8,nhid=1024,nlayers=10,dropout=0,
        y_encoder=encoders.Linear(1,512),pos_encoder=positional_encodings.NoPositionalEncoding(512),
        decoder_dict={'standard':(None,2)},model_para_dict={'num_R':500,'last_layer_no_R':False})
    model.criterion=nn.CrossEntropyLoss(weight=torch.ones(2)/2,reduction='none',ignore_index=-33)
    model.load_state_dict({k.removeprefix('model.'):v for k,v in state.items() if k.startswith('model.')},strict=True)
    return model.to(device).eval()

@torch.inference_mode()
def layer_logits(model,context,queries,device='mps'):
    """Unchanged layers and shared final head; no labels or parameter updates."""
    n=len(context)
    x=torch.as_tensor(np.concatenate([context,queries]),dtype=torch.float32,device=device).unsqueeze(1)
    output=model.encoder(x)
    if model.input_ln is not None: output=model.input_ln(output)
    if model.pos_encoder is not None:output=model.pos_encoder(output)
    logits=[]
    for layer in model.transformer_encoder.layers:
        output=layer(output,src_mask=n,src_key_padding_mask=None)
        logits.append(model.decoder_dict['standard'](output[n:]).squeeze(1).cpu().numpy())
    return np.stack(logits)
