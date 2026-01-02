import torch
from torch import nn
from model_defs import *

from ugmm_net import Layer

class uGMMLayer(Layer): 
    def __init__(self, n_nodes_in, n_nodes, dropout=0.0):
        super(uGMMLayer, self).__init__(dropout)
        self.type = TYPE_UGMM_LAYER
        self.n_nodes_in = n_nodes_in
        self.n_nodes = n_nodes
        self.dropout = dropout

        self.mu = nn.Parameter(torch.randn(self.n_nodes, self.n_nodes_in))
        self.std = nn.Parameter(torch.log(torch.rand(self.n_nodes, self.n_nodes_in)))
        self.w = nn.Parameter(torch.rand(self.n_nodes, self.n_nodes_in))
        self.LOG_SQRT_2PI = torch.log(torch.sqrt(2 * torch.tensor(3.141592653589793)))              
   
    def forward(self, x):
        x = x.unsqueeze(1)
        std = self.std.exp()
        w = self.w
        if self.training and self.dropout > 0.0:
            dropout_mask = self._dropout(w)
            w = w + dropout_mask        
        x = -(x - self.mu)**2 / (2*std**2) - torch.log(std) - self.LOG_SQRT_2PI         
        x = x + w.log_softmax(dim=1)
        x = torch.logsumexp(x, dim=2)
        return x

    def forward_mpe(self, x):
        x = x.unsqueeze(2)
        std = self.std.exp()
        w = self.w
        x = -(x - self.mu)**2 / (2*std**2) - torch.log(std) - self.LOG_SQRT_2PI             
        x = x + w.log_softmax(dim=1)
        x = torch.logsumexp(x, dim=3, keepdim=False)
        self.output = x
        return x     

    def forward_mpe_input(self, x, mpe_var, mpe_states):
        batch_size = x.size(0)         
        n_states = len(mpe_states)
        x = x.expand(n_states, batch_size, x.shape[-1])
        y = x.clone()
        for i in range(0, n_states):
            y[i,:, mpe_var] = mpe_states[i]
        
        return self.forward_mpe(y)
        
class MaxLayer(Layer): 
    def __init__(self, n_nodes_in, n_nodes, dropout=0.0):
        super(MaxLayer, self).__init__(dropout)
        self.type = TYPE_UGMM_LAYER
        self.n_nodes_in = n_nodes_in
        self.n_nodes = n_nodes
        self.dropout = dropout

        self.mu = nn.Parameter(torch.randn(self.n_nodes, self.n_nodes_in))
        self.std = nn.Parameter(torch.log(torch.rand(self.n_nodes, self.n_nodes_in)))
        self.w = nn.Parameter(torch.rand(self.n_nodes, self.n_nodes_in))

        self.LOG_SQRT_2PI = torch.log(torch.sqrt(2 * torch.tensor(3.141592653589793)))              

    def forward(self, x):
        x = x.unsqueeze(1)
        std = self.std.exp() 
        w = self.w
        if self.training and self.dropout > 0.0:
            dropout_mask = self._dropout(k)
            w = w + dropout_mask
        x = -(x - self.mu)**2 / (2*std**2) - torch.log(std) - self.LOG_SQRT_2PI         
        x = x + w.log_softmax(dim=1)
        x, idx = torch.max(x, dim=2)
        return x      

    def forward_mpe(self,x ):
        x = x.unsqueeze(2)
        std = self.std.exp()
        k = self.k
        x = -(x - self.mu)**2 / (2*std**2) - torch.log(std) - self.LOG_SQRT_2PI             
        x = x + k.log_softmax(dim=1)
        x, _ = torch.max(x, dim=3, keepdim=False)
        self.output = x
        return x