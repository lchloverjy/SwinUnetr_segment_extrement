import os
import json
from collections import OrderedDict

root_path = r"./dataset"
path_imagesTr = os.path.join(root_path, "imagesTr")
path_labelsTr = os.path.join(root_path, "labelsTr")
output_json_path = os.path.join(root_path, "dataset_test.json") 



def get_nii(folder):
    return sorted([f for f in os.listdir(folder) if f.endswith('.nii.gz')])

tr_imgs = get_nii(path_imagesTr)
all_lbls = set(get_nii(path_labelsTr)) 


valid_pairs = []
for name in tr_imgs:
    if name in all_lbls:
        valid_pairs.append(name)
    else:
        print(f"警告: 训练图像 {name} 缺失标签，已忽略")

valid_pairs.sort() 


if len(valid_pairs) <= 10:
    raise ValueError("数据不足，无法切分验证集！")

val_list = valid_pairs[-10:]
train_list = valid_pairs[:-10]

print(f"训练集数量: {len(train_list)}")
print(f"验证集数量: {len(val_list)}")


json_dict = OrderedDict()
json_dict['name'] = "heart"
json_dict['description'] = "Training Dataset"
json_dict['tensorImageSize'] = "3D"
json_dict['release'] = "0.0"
json_dict['modality'] = {"0": "CTA"}
json_dict['labels'] = {"0": "Background", "1": "Structure"} 
json_dict['numTraining'] = len(train_list)

json_dict['training'] = []
for name in train_list:
    json_dict['training'].append({
        'image': f"./imagesTr/{name}",
        'label': f"./labelsTr/{name}"
    })

json_dict['validation'] = []
for name in val_list:
    json_dict['validation'].append({
        'image': f"./imagesTr/{name}",
        'label': f"./labelsTr/{name}"
    })


with open(output_json_path, 'w') as f:
    json.dump(json_dict, f, indent=4, sort_keys=False)

print(f"训练集 JSON 生成完毕: {output_json_path}")