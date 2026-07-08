import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self,d_model = 512, num_heads = 8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model// num_heads

        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)
        self.W_o = nn.Linear(d_model,d_model)

    def forward(self,x,mask =None):
        batch_size, seq_len,_=x.shape

        Q = self.W_q(x)  # [batch, seq, d_model]
        K = self.W_k(x)
        V = self.W_v(x)

        Q = Q.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)
        K = K.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)
        V = V.view(batch_size,seq_len,self.num_heads,self.d_k).transpose(1,2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores  =  scores.mask_filled(mask == 0,float('-inf'))
        attn_weights  =  torch.softmax(scores,dim = -1)

        output =  torch.matmul(attn_weights,V)

        output = output.transpose(1,2).contiguous().view(batch_size,seq_len,self.d_model)

        output = self.W_o(output)
        return output