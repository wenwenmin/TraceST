import os
import sys
import tempfile
import pandas as pd
import scanpy as sc

def main(sc_file, st_file, output_dir, cell_key='celltype', seed=None):
    # 将当前的 TOSICA 目录加入到 sys.path 以便导入 TOSICA 模块
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    import TOSICA
    
    output_file_path = os.path.join(output_dir, 'TOSICA')
    os.makedirs(output_file_path, exist_ok=True)
    
    # 加载数据（由于外部已经对齐，直接读取即可）
    ref_adata = sc.read_h5ad(sc_file)
    query_adata = sc.read_h5ad(st_file)
    
    # 隔离模型训练时产生的权重文件和缓存文件，防止污染主工作区
    with tempfile.TemporaryDirectory(prefix='tosica_tmp_') as tmp_dir:
        original_cwd = os.getcwd()
        os.chdir(tmp_dir)
        try:
            # 论文中说的 "default parameters"，TOSICA 底层源码里 epochs 默认是 10
            epochs = 10
            project_name = 'tosica_proj'
            
            # gmt_path 选择：如果 sc 数据集路径中有 'mouse' 就设为 mouse_gobp，其余默认（例如 NSCLC, Pancreas 等）都是 human_gobp
            gmt_path = 'mouse_gobp' if 'mouse' in str(sc_file).lower() else 'human_gobp'
            
            # 此时全部以 default parameters 调用，并且加上了 mask
            TOSICA.train(
                ref_adata, 
                gmt_path=gmt_path,
                label_name=cell_key,
                epochs=epochs,
                project=project_name,
                seed=seed  # 传递seed参数
            )
            
            # 模型预测
            model_weight_path = f'./{project_name}/model-{epochs-1}.pth'
            new_adata = TOSICA.pre(
                query_adata, 
                model_weight_path=model_weight_path, 
                project=project_name
            )
            
            # 将生成的特征权重文件也拷贝到最后的输出目录
            import shutil
            weight_csv = f'./{project_name}/gene2token_weights.csv'
            if os.path.exists(weight_csv):
                shutil.copy(weight_csv, os.path.join(output_file_path, 'gene2token_weights.csv'))
                
        finally:
            os.chdir(original_cwd)
            
    # 从返回的 adata 提取结果并保存，直接输出预测标签和概率
    result_df = pd.DataFrame(index=new_adata.obs_names)
    if 'Prediction' in new_adata.obs.columns:
        result_df['Prediction'] = new_adata.obs['Prediction']
    if 'Probability' in new_adata.obs.columns:
        result_df['Probability'] = new_adata.obs['Probability']
            
    result_df.to_csv(os.path.join(output_file_path, 'TOSICA_result.csv'))
