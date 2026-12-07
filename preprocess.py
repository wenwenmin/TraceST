import numpy as np
import scanpy as sc
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import scanpy
from scipy import sparse


def get_KNN_edge_index(pos, Kn=3):
    nbrs = NearestNeighbors(n_neighbors=Kn + 1, algorithm="auto").fit(pos)
    distances, indices = nbrs.kneighbors(pos)
    edge_list = np.array([[i, indices[i, j]] for i in range(len(pos)) for j in range(1, Kn + 1)])

    return edge_list


def load_data(scfilename, srtfilename, Kn=3):
    sc_adata = sc.read_h5ad(scfilename)
    srt_adata = sc.read_h5ad(srtfilename)

    cell_type = sorted(list(set(sc_adata.obs["label"])))

    sc_x = sc_adata.X
    sc_y = list(sc_adata.obs["label"])
    srt_x = srt_adata.X
    srt_p = srt_adata.obs[["x", "y"]]

    cell_type_dict = {}
    inverse_dict = {}
    for i, cell_type in enumerate(cell_type):
        cell_type_dict[cell_type] = i
        inverse_dict[i] = cell_type
    sc_y = np.array([cell_type_dict[x] for x in sc_y])

    srt_edges = get_KNN_edge_index(srt_p, Kn)
    undirected_edges = []
    for edge in srt_edges:
        u, v = edge
        undirected_edges.append([u, v])
        undirected_edges.append([v, u])
    srt_edges = undirected_edges

    if sparse.issparse(sc_x):
        sc_x = sc_x.toarray()
    if sparse.issparse(srt_x):
        srt_x = srt_x.toarray()

    srt_x = np.nan_to_num(srt_x, nan=0)
    sc_x = np.nan_to_num(sc_x, nan=0)

    epsilon = 1e-8
    means = np.mean(sc_x, axis=1, keepdims=True)
    stds = np.std(sc_x, axis=1, keepdims=True)
    stds[stds == 0] = epsilon
    sc_x = (sc_x - means) / stds

    means = np.mean(srt_x, axis=1, keepdims=True)
    stds = np.std(srt_x, axis=1, keepdims=True)
    stds[stds == 0] = epsilon
    srt_x = (srt_x - means) / stds

    return sc_x, sc_y, srt_x, srt_edges, cell_type_dict, inverse_dict
