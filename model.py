import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch.nn.functional import cosine_similarity


def gram_matrix(feat):
    b, d = feat.shape
    G = torch.mm(feat.t(), feat)  # d x b * b x d = d x d
    return G.div(b) 



class MLP_Simple(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(MLP_Simple, self).__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()
    
    def forward(self, x, use_norm=True):
        x = self.linear(x)
        if use_norm:
            x = self.norm(x)
            x = self.relu(x)
        return x


class ReferenceAnchoredStyleTransfer(nn.Module):
    def __init__(self, input_dim, hidden_dims, style_dim=None, act=F.relu):
        super(ReferenceAnchoredStyleTransfer, self).__init__()
        self.act = act
        self.hidden_dims = hidden_dims
        self.n_layers = len(hidden_dims)
        self.input_dim = input_dim
        
        dims = [input_dim] + list(hidden_dims)
        
        self.sc_cont_encoders = nn.ModuleList()
        for i in range(self.n_layers):
            self.sc_cont_encoders.append(MLP_Simple(dims[i], dims[i+1]))

        self.st_cont_encoders = nn.ModuleList()
        self.st_style_encoders = nn.ModuleList()
        for i in range(self.n_layers):
            self.st_cont_encoders.append(MLP_Simple(dims[i], dims[i+1]))
            self.st_style_encoders.append(MLP_Simple(dims[i], dims[i+1]))
        
        self.content_dim = hidden_dims[-1] if hidden_dims else input_dim
        
        reversed_dims = list(hidden_dims[::-1]) + [input_dim]
        self.decoders = nn.ModuleList()
        for i in range(len(reversed_dims) - 1):
            self.decoders.append(MLP_Simple(reversed_dims[i], reversed_dims[i+1]))
    
    def encode_sc_content(self, x):
        features = []
        for encoder in self.sc_cont_encoders:
            x = encoder(x)
            features.append(x)
        return features
    
    def encode_st_content(self, x):
        features = []
        for encoder in self.st_cont_encoders:
            x = encoder(x)
            features.append(x)
        return features
    
    def encode_st_style(self, x):
        features = []
        for encoder in self.st_style_encoders:
            x = encoder(x)
            features.append(x)
        return features
    
    def decode_multilayer(self, cont_features, style_features):
        x = cont_features[-1] * style_features[-1]
        
        for i, decoder in enumerate(self.decoders):
            use_norm = (i < len(self.decoders) - 1)
            x = decoder(x, use_norm=use_norm)
            
            if i < len(self.decoders) - 1:
                enc_idx = self.n_layers - 2 - i
                if enc_idx >= 0:
                    residual = cont_features[enc_idx] * style_features[enc_idx]
                    x = x + residual
        
        return x
    
    def forward(self, sc_x, st_x):
        """
        Encode SC/ST features and reconstruct ST from its own content/style.

        Cross-domain denoised ST features are built explicitly in TraceST.py
        with matched or global SC content, avoiding implicit SC/ST batch pairing.
        """
        sc_cont = self.encode_sc_content(sc_x)
        st_cont = self.encode_st_content(st_x)
        st_style = self.encode_st_style(st_x)
        st_recon = self.decode_multilayer(st_cont, st_style)

        return {
            'sc_cont': sc_cont,
            'st_cont': st_cont,
            'st_style': st_style,
            'st_recon': st_recon
        }


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, act=F.relu):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList()
        self.act = act
        
        if len(hidden_dims) >= 1:
            self.layers.append(nn.Linear(input_dim, hidden_dims[0]))
        
        for i in range(len(hidden_dims) - 1):
            self.layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1]))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        x = self.layers[-1](x)
        return x


class Decoder(nn.Module): 
    def __init__(self, hidden_dims,input_dim,act=F.relu):
        super(Decoder, self).__init__()
        reversed_dims = hidden_dims[::-1]
        self.layers = nn.ModuleList()
        self.act = act
        
        if len(reversed_dims) > 1:
            for i in range(len(reversed_dims) - 1):
                self.layers.append(nn.Linear(reversed_dims[i], reversed_dims[i+1]))
            
        self.layers.append(nn.Linear(reversed_dims[-1], input_dim))
        
    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        x = self.layers[-1](x)
        return x


class Classifier(nn.Module):
    def __init__(self, latent_dim, num_classes):
        super(Classifier, self).__init__()
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, z):
        return self.fc(z)

    
class ReferenceAutoencoderClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims, num_classes):
        super(ReferenceAutoencoderClassifier, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dims)
        self.cls = Classifier(hidden_dims[-1], num_classes)
        self.decoder = Decoder(hidden_dims, input_dim)

    def forward(self, x):
        z = self.encoder(x)
        class_logits = self.cls(z)
        recon_x = self.decoder(z)
        return z, class_logits, recon_x

# Spatial graph annotator used in Stage 3.
class SpatialGraphAnnotator(nn.Module):
    def __init__(self, in_features, embedding_dims, cls_num, act=F.relu):
        super(SpatialGraphAnnotator, self).__init__()
        self.in_features = in_features
        self.embedding_dims = embedding_dims
        self.act = act
        self.cls_num=cls_num
        
        self.g_encoder = nn.ModuleList()
        self.g_encoder.append(SAGEConv(in_features, embedding_dims[0]))

        for i in range(len(embedding_dims) - 1):
            self.g_encoder.append(SAGEConv(embedding_dims[i], embedding_dims[i+1]))

        self.cls2 = nn.Linear(embedding_dims[-1], cls_num)

    def forward(self, x, edge_index):
        
        for conv in self.g_encoder[:-1]:
            x = self.act(conv(x, edge_index))
            
        x = self.g_encoder[-1](x, edge_index)
        
        emb = self.act(x)
        
        clas = self.cls2(emb)
        
        return clas
