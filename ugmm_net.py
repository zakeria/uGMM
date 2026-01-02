import torch
from torch import nn

class uGMMNet(nn.Module):
    def __init__(self, dropout=0.0):
        super(uGMMNet, self).__init__()
        self.layers = nn.ModuleList()
        self.dropout = dropout
    
    def add_layer(self, layer):
        self.layers.append(layer)

    def infer(self, x):
        n_layers = len(self.layers)
        leaf_layer = self.layers[0]
        y = leaf_layer.forward(x)
        for i in range(1, n_layers):
            layer = self.layers[i]
            y = layer.eval(y)        
        return y

    def infer_mpe(self, x, mpe_vars, mpe_states):
        n_layers = len(self.layers)
        input_layer = self.layers[0]
        y = input_layer.eval_mpe_input(x, mpe_vars, mpe_states)
        for i in range(1, n_layers):
            layer = self.layers[i]
            y = layer.eval_mpe(y)    
        return y

class Layer(nn.Module):
    def __init__(self, dropout=0.0):
        super(Layer, self).__init__()
        self.dropout = dropout
        self.training = False
        self.dropout_dist = torch.distributions.Bernoulli(probs=self.dropout)

    def _dropout(self, x: torch.Tensor):
        dropout_mask = self.dropout_dist.sample(x.shape,).float()
        dropout_mask[dropout_mask == 1] = -torch.inf
        return dropout_mask.to(x.device)    


    def eval(self, x):
        return self.forward(x)
    
    def eval_mpe(self, x):
        return self.forward_mpe(x)
   
    def eval_mpe_input(self, x, mpe_vars, mpe_states):
        return self.forward_mpe_input(x, mpe_vars, mpe_states)
 