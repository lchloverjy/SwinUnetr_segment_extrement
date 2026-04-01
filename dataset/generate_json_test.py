import os
import json
from collections import OrderedDict


root_path = r"./dataset"
path_imagesTs = os.path.join(root_path, "imagesTs")
path_labelsTr = os.path.join(root_path, "labelsTr")  
output_json_path = os.path.join(root_path, "dataset_test.json")

ts_imgs = sorted([f for f in os.listdir(path_imagesTs) if f.endswith('.nii.gz')])
all_lbls = set(os.listdir(path_labelsTr))




test_list = []
for name in ts_imgs:
    entry = {'image': f"./imagesTs/{name}"}


    if name in all_lbls:
        entry['label'] = f"./labelsTr/{name}"

    test_list.append(entry)


json_dict = OrderedDict()
json_dict['name'] = "heart_test"
json_dict['description'] = "Testing Dataset"
json_dict['numTest'] = len(test_list)
json_dict['testing'] = test_list

with open(output_json_path, 'w') as f:
    json.dump(json_dict, f, indent=4, sort_keys=False)

print(f"测试集 JSON 生成完毕: {output_json_path}")