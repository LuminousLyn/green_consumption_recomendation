import pandas as pd
import numpy as np
from scipy import stats

# 1. 数据读取与预处理
def load_data(file_path):
    df = pd.read_excel(file_path)
    # 填充车名（假设相同carid的车名相同）
    df['carname'] = df['carname'].fillna(method='ffill')
    # 计算总评论数（如果all_count列不存在）
    if 'all_count' not in df.columns:
        df['all_count'] = df[['非常差VB', '比较差MB', '一般G', '比较好MG', '非常好VG']].sum(axis=1)
    return df

# 2. 情感概率计算
def calculate_sentiment_prob(df):
    sentiment_cols = ['非常差VB', '比较差MB', '一般G', '比较好MG', '非常好VG']
    for col in sentiment_cols:
        df[f'p_{col}'] = df[col] / df['all_count']
    return df

# 3. IT2FS计算核心函数
def calculate_it2fs(row, alpha=0.88, beta=0.88, lamda=2.25, accuracy=0.85):
    # 情感权重
    weights = {
        '非常好VG': 1.0,
        '比较好MG': 0.75,
        '一般G': 0.5,
        '比较差MB': 0.25,
        '非常差VB': 0.0
    }
    
    # 假设的情感分类精确率
    precision = {
        '非常好VG': 0.85,
        '比较好MG': 0.85,
        '一般G': 0.85,
        '比较差MB': 0.85,
        '非常差VB': 0.85
    }
    
    # 计算概率
    p = {
        'VB': float(row['p_非常差VB']),
        'MB': float(row['p_比较差MB']),
        'G': float(row['p_一般G']),
        'MG': float(row['p_比较好MG']),
        'VG': float(row['p_非常好VG'])
    }
    
    # 1. 计算核心参数c
    c = float(weights['非常好VG'] * p['VG'] + 
              weights['比较好MG'] * p['MG'] + 
              weights['一般G'] * p['G'] + 
              weights['比较差MB'] * p['MB'] + 
              weights['非常差VB'] * p['VB'])
    
    # 2. 计算考虑精确率的b
    b = float(weights['非常好VG'] * precision['非常好VG'] * p['VG'] +
              weights['比较好MG'] * precision['比较好MG'] * p['MG'] +
              weights['一般G'] * precision['一般G'] * p['G'] +
              weights['比较差MB'] * precision['比较差MB'] * p['MB'] +
              weights['非常差VB'] * precision['非常差VB'] * p['VB'])
    
    # 3. 计算方差
    sigma = float((weights['非常好VG']-c)**2 * p['VG'] +
                  (weights['比较好MG']-c)**2 * p['MG'] +
                  (weights['一般G']-c)**2 * p['G'] +
                  (weights['比较差MB']-c)**2 * p['MB'] +
                  (weights['非常差VB']-c)**2 * p['VB'])
    
    sigma_star = 0.25  
    
    # 4. 计算UMF参数
    sqrt_ratio = np.sqrt(sigma / sigma_star)
    a = max(float(b - 0.5 * sqrt_ratio), 0.0)
    d = min(float(c + 0.5 * sqrt_ratio), 1.0)
    
    # 5. 计算LMF参数
    a_prime = max(float(b - accuracy * 0.5 * sqrt_ratio), 0.0)
    d_prime = min(float(c + accuracy * 0.5 * sqrt_ratio), 1.0)
    
    # 6. 返回IT2FS表示
    it2fs = {
        'UMF': (a, b, c, d, 1.0),      # (a, b, c, d; height)
        'LMF': (a_prime, b, c, d_prime, accuracy),
        'original_probs': p,
        'sigma': sigma
    }
    
    return it2fs

# 4. 主处理函数
def process_file(file_path, output_file=None):
    # 加载数据
    df = load_data(file_path)
    
    # 计算情感概率
    df = calculate_sentiment_prob(df)
    
    # 对每行数据计算IT2FS
    results = []
    for idx, row in df.iterrows():
        if pd.isna(row['attribute']):
            continue
            
        try:
            it2fs = calculate_it2fs(row)
            
            result = {
                'carid': row['carid'],
                'carname': row['carname'],
                'attribute': row['attribute'],
                'all_count': int(row['all_count']),
                'IT2FS_UMF': str(it2fs['UMF']),  # 转换为字符串便于存储
                'IT2FS_LMF': str(it2fs['LMF']),
                'p_VB': float(it2fs['original_probs']['VB']),
                'p_MB': float(it2fs['original_probs']['MB']),
                'p_G': float(it2fs['original_probs']['G']),
                'p_MG': float(it2fs['original_probs']['MG']),
                'p_VG': float(it2fs['original_probs']['VG']),
                'sigma': float(it2fs['sigma'])
            }
            results.append(result)
        except Exception as e:
            print(f"Error processing row {idx}: {e}")
            continue
    
    # 转换为DataFrame
    result_df = pd.DataFrame(results)
    
    # 保存结果
    if output_file:
        result_df.to_excel(output_file, index=False)
    
    return result_df

# 5. 示例使用
if __name__ == "__main__":
    input_file = "PRED2.xlsx"
    output_file = "IT2FS_Results_final.xlsx"
    
    print(f"正在处理文件: {input_file}")
    try:
        results = process_file(input_file, output_file)
        print(f"处理完成，结果已保存到: {output_file}")
        print("\n示例结果（前3行）：")
        print(results.head(3))
    except Exception as e:
        print(f"处理过程中发生错误: {e}")