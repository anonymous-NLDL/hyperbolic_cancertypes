import pandas as pd

import torch 
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from hypll.tensors import ManifoldParameter, ManifoldTensor, TangentTensor
from hypll.manifolds.poincare_ball import PoincareBall, Curvature

from tqdm import tqdm   

def count_parameters(model: torch.nn.Module) -> int:
    """
    Counts the number of trainable parameters in a model.

    Parameters:
    - model (torch.nn.Module): The model to count the parameters of.

    Returns:
    - int: The number of trainable parameters in the model.
    """
    total = 0 
    for p in model.parameters():
        if not p.requires_grad:
            continue

        tensor = getattr(p, 'tensor', p)
        total += tensor.numel()
    return total
    
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_prototype_labels(file: str): 
    class_info = pd.read_csv(file)[['class_name', 'class_index']]
    class_dict = {idx: class_name for idx, class_name in zip(class_info['class_index'], class_info['class_name'])}
    labels = [class_dict[i] for i in range(len(class_dict))]
    return labels


class Attention(nn.Module):
    def __init__(self, embed_dim, heads=8, dropout=0.0):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, heads, dropout=dropout, batch_first=True)
    
    def forward(self, x, visualize = False):
        output, attn_weights = self.attention(x, x, x)

        if visualize:
            return output, attn_weights
        
        return output
        

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, heads, ff_hidden_mult=4, dropout=0.0):
        super().__init__()
        
        self.attention = Attention(embed_dim, heads=heads, dropout=dropout)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_mult * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden_mult * embed_dim, embed_dim)
        )

        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        attended = self.attention(self.norm1(x))
        
        x = x + self.dropout(attended)

        ff_out = self.ff(self.norm2(x))
        x = x + self.dropout(ff_out)

        return x

class SNVHead(nn.Module):
    #def __init__(self, k, reducer_dim, mut_embd, dropout = 0.1) -> None:
    def __init__(self, k, mut_embd) -> None:
        super(SNVHead, self).__init__()
        self.fc = nn.Linear(k*4, mut_embd)
        self.norm = nn.LayerNorm(mut_embd)
        self.activation = nn.ReLU()
        #self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor):
        #x shape is (batch_size, l, k, 4)
        x = self.fc(x) #Apply linear layer to get (batch_size, l, embedding_dim)
        x = self.norm(x) #Apply layer normalization to get (batch_size, l, embedding_dim)
        x = self.activation(x)
        #x = self.dropout(x)
        return x
    
class cancer_transformer(nn.Module):
    def __init__(self, k, embd_dim=256, euclidean_dim=128, dropout=0.0, n_head=1, n_layer=1, device='cpu') -> None:
        super().__init__()        
        tblocks = []
        for i in range(n_layer):
            tblocks.append(TransformerBlock(embed_dim=embd_dim, heads=n_head, dropout=dropout))

        
        self.SNVHead = SNVHead(k+1, embd_dim)
        self.transformer = nn.Sequential(
            *tblocks,
            nn.LayerNorm(embd_dim),
        )
        self.project = nn.Linear(embd_dim, euclidean_dim)

    
    def forward(self, x):
        x = self.SNVHead(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.project(x)

        x = F.normalize(x, p=2, dim=-1) # * 0.1 Multiply by small constant to avoid being near the boundary in hyperbolic space

        return x  


class cancer_classifier_hyperbolic(nn.Module): 
    def __init__(self, k, embd_dim=256, euclidean_dim=128, dropout=0.0, n_head=1, n_layer=1, hyperbolic=False, c=0.05, r=3.0, n_classes=27, temperature = 1, prototype_type='random', clipping=True, clip_r = 3.0) -> None:
        super().__init__()

        assert prototype_type in ['random', 'boundary'] or isinstance(prototype_type, torch.Tensor), "Invalid prototype type. Must be 'random', 'boundary' or a tensor."

        self.device = 'cpu'
        if torch.cuda.is_available():
            self.device = 'cuda'

        self.encoder = cancer_transformer(k, embd_dim, euclidean_dim, dropout, n_head, n_layer, device=self.device)

        self.hyperbolic = hyperbolic

        # If working in hyperbolic space
        if hyperbolic: 
            self.c = c
            self.temperature = temperature
            self.clipping = clipping
            self.clip_r = clip_r

            self.manifold = PoincareBall(c=Curvature(c))
            if prototype_type == 'random': 
                prototypes = self._random_prototypes(n_classes, euclidean_dim)
            elif prototype_type == 'boundary':
                prototypes = self._boundary_prototypes(n_classes, euclidean_dim, r)
            elif isinstance(prototype_type, torch.Tensor):
                prototypes = prototype_type

            self.prototypes = ManifoldParameter(prototypes.to(self.device), manifold=self.manifold, man_dim=-1) # Initialize prototypes close to origin. Small random values are good to avoid being near the boundary. 
        
        else: 
            self.classifier = nn.Linear(euclidean_dim, n_classes)  
    
    def _random_prototypes(self, n_classes, dim):
        return torch.randn(n_classes, dim, device=self.device) * 0.01

    def _boundary_prototypes(self, n_classes, dim, r):
        #directions = torch.randn(n_classes, dim, device=self.device)
        #directions = directions / directions.norm(dim=-1, keepdim=True)

        #tangent_vectors = directions * r

        #return self.manifold.expmap(TangentTensor(tangent_vectors, man_dim=-1, manifold=self.manifold)).tensor

        angles = torch.linspace(0, 2 * torch.pi, steps=n_classes + 1, device=self.device)[:-1]  # Exclude last point to avoid duplication
        directions = torch.zeros((n_classes, dim), device=self.device)
        directions[:, 0] = torch.cos(angles)
        directions[:, 1] = torch.sin(angles)

        tangent_vectors = directions * r  # Scale to radius r
        prototypes = self.manifold.expmap(TangentTensor(tangent_vectors, man_dim=-1, manifold=self.manifold)).tensor 

        prototypes = prototypes / torch.clamp(prototypes.norm(dim=-1, keepdim=True), min=1.0 + 1e-5)
        return prototypes
    
    
    def forward(self, x, plot_prototypes=False):
        # Feed Data through Encoder (euclidean space)
        x = self.encoder(x)

        if self.hyperbolic:
            if self.clipping: 
                x = clip_hyperbolic(x, self.manifold, r=self.clip_r)

            x_tangents = TangentTensor(data=x, man_dim=-1, manifold=self.manifold)
            x = self.manifold.expmap(x_tangents)

            proto_tangents = TangentTensor(data=self.prototypes.tensor, man_dim=-1, manifold=self.manifold)
            prototypes = self.manifold.expmap(proto_tangents)

            logits = (-self.manifold.dist(x=x.unsqueeze(1), y=prototypes.unsqueeze(0)) / self.temperature)  # Negative distances as logits

        else: 
            logits = self.classifier(x)

        
        if plot_prototypes:
            return logits, x
        return logits

def clip_hyperbolic(x_e, manifold, r=3.0):
    norm = x_e.norm(dim=-1, keepdim=True)
    scale = torch.clamp(r / (norm + 1e-9), max=1.0)
    x_clipped = scale * x_e

    return x_clipped

def lorenz_factor(x, c=1.0, dim=-1, keepdim=False):
    return 1 / torch.sqrt(1 - c * x.pow(2).sum(dim=dim, keepdim=keepdim))
    
def k2p(x, c=1.0):
    """
    Projects a point from the Klein model to the Poincare model.
    """
    denom = 1 + torch.sqrt(1 - c * x.pow(2).sum(dim=-1, keepdim=True))
    return x / denom
    
def p2k(x, c=1.0):  
    """
    Projects a point from the Poincare model to the Klein model.
    """
    denom = 1 + c * x.pow(2).sum(dim=-1, keepdim=True)
    return 2 * x / denom
    
def poincare_mean(x, manifold, dim=0, c=1.0):

    x = p2k(x.tensor, c=c)  # Project to Klein model

    # Calculate mean 
    lambda_x = lorenz_factor(x, c=c, keepdim=True) 
    mean_klein = torch.sum(lambda_x * x, dim=dim, keepdim=True) / torch.sum(lambda_x, dim=dim, keepdim=True)

    mean = k2p(mean_klein, c=c)  # Project back to Poincare model

    return ManifoldTensor(data=mean.squeeze(dim), manifold=manifold, man_dim=-1)

def calculate_hyperbolic_prototypes(model: cancer_classifier_hyperbolic, c, data, n_classes: int, device: str):
    """
    Calculate the hyperbolic prototypes for each class based on the mean of the embeddings in hyperbolic space.
    """
    # Store embeddings and labels
    embeddings = []
    labels = [] 

    model = model.encoder.to(device)

    data_loader = DataLoader(data, batch_size=1)

    with torch.no_grad():
        progress = tqdm(total=len(data_loader), desc='Calculating Prototypes', unit='batch')
        for muttoken, target in data_loader:
            muttoken, target = muttoken.to(device), target.to(device)


            z = model(muttoken)  # Get euclidean embeddings

            embeddings.append(z)
            labels.append(target)
            progress.update(1)
        progress.close()
    
    embeddings = torch.cat(embeddings, dim=0)
    labels = torch.cat(labels, dim=0)

    prototypes_euc = torch.zeros((n_classes, embeddings.size(1)), device=device)

    for class_idx in range(n_classes):
        class_embeddings = embeddings[labels == class_idx]
        if class_embeddings.numel() == 0:
            continue
        prototypes_euc[class_idx] = embeddings[labels == class_idx].mean(dim=0)
    
    return torch.Tensor(prototypes_euc)
