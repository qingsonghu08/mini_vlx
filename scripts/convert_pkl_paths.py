import pickle
import os

def replace_paths_in_data(obj, old_path, new_path):
    """递归地替换数据结构中的路径"""
    if isinstance(obj, str):
        # 如果是字符串，直接替换
        return obj.replace(old_path, new_path)
    elif isinstance(obj, list):
        # 如果是列表，对每个元素递归处理
        return [replace_paths_in_data(item, old_path, new_path) for item in obj]
    elif isinstance(obj, dict):
        # 如果是字典，对每个值递归处理
        return {key: replace_paths_in_data(value, old_path, new_path) for key, value in obj.items()}
    elif isinstance(obj, tuple):
        # 如果是元组，对每个元素递归处理后转回元组
        return tuple(replace_paths_in_data(item, old_path, new_path) for item in obj)
    else:
        # 其他类型保持不变
        return obj


def main():
    # 定义路径
    pkl_file = '/home/uhq4sgh/code/mini_vlx/database/BUCKET2DATA.pkl'
    output_file = '/home/uhq4sgh/code/mini_vlx/database/BUCKET2DATA_v2.pkl'
    
    old_path = '/home/hin4sgh/simlingo_vlx/database'
    new_path = '/home/uhq4sgh/code/mini_vlx/database'
    
    print(f"读取文件: {pkl_file}")
    
    # 读取原始pkl文件
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    print(f"数据类型: {type(data)}")
    print(f"数据项数: {len(data) if isinstance(data, (dict, list)) else 'N/A'}")
    
    # 替换路径
    print(f"\n开始替换路径...")
    print(f"  旧路径: {old_path}")
    print(f"  新路径: {new_path}")
    
    new_data = replace_paths_in_data(data, old_path, new_path)
    
    # 统计替换数量（简单验证）
    if isinstance(new_data, dict):
        total_paths = sum(len(v) if isinstance(v, list) else 1 for v in new_data.values())
        print(f"  总路径数: {total_paths}")
    
    # 保存新的pkl文件
    print(f"\n保存新文件: {output_file}")
    with open(output_file, 'wb') as f:
        pickle.dump(new_data, f)
    
    print("✓ 完成!")
    
    # 验证：随机检查一条记录
    if isinstance(new_data, dict):
        first_key = list(new_data.keys())[0]
        first_value = new_data[first_key]
        if isinstance(first_value, list) and len(first_value) > 0:
            print(f"\n验证示例 - 第一条记录的第一个路径:")
            print(f"  {first_value[0]}")
            if new_path in first_value[0]:
                print("  ✓ 路径替换成功!")
            else:
                print("  ⚠ 未找到新路径")


if __name__ == '__main__':
    main()
