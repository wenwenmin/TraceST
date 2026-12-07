"""读取数据"""
import copy
import multiprocessing as mp
import anndata as ad
import torch
import os
import sys
import time

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir
sys.path.insert(0, project_root)

from .model import init_model
from . import data_utils

import torch
print("cuda is available:    ",torch.cuda.is_available())


def main(sc_file, st_file, output_dir, cell_key='celltype'):
    start_time = time.time()
    
    st_ad1 = ad.read_h5ad(st_file)
    sc_data1 = ad.read_h5ad(sc_file)
    st_ad = copy.deepcopy(st_ad1)
    sc_data = copy.deepcopy(sc_data1)
    
    output_path = os.path.join(output_dir, 'Spiont')
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    
    model = init_model(sc_ad=sc_data,
                       st_ad=st_ad,
                       celltype_key=cell_key,
                       n_top_markers=500,
                       n_top_hvg=2500,
                       use_gpu=True,
                       )
    
    model.model_train(sm_lr=0.01, st_lr=0.01)
    pre = model.deconv_spatial()
    pre.to_csv(os.path.join(output_path, 'Spiont_result.csv'))

    end_time = time.time()
    total_time = end_time - start_time
    print(f"Spiont Total time taken: {total_time:.2f} seconds")


if __name__ == '__main__':
    sc_file = os.path.join(project_root, 'Datasets', 'scRNA_commmon_genes.h5ad')
    st_file = os.path.join(project_root, 'Datasets', 'Spatial_ST1_commmon_genes.h5ad')
    main(sc_file, st_file, 'Results', 'celltype')
