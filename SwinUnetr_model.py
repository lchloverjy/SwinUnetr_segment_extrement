import os
import shutil
import tempfile
import pickle
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch

from monai.losses import DiceCELoss
from monai.inferers import sliding_window_inference
from monai.transforms import (
    AsDiscrete,
    EnsureChannelFirstd,
    Compose,
    CropForegroundd,
    LoadImaged,
    Orientationd,
    RandFlipd,
    RandCropByPosNegLabeld,
    RandShiftIntensityd,
    ScaleIntensityRanged,
    Spacingd,
    RandRotate90d,
    ResizeWithPadOrCropd,
)
from monai.config import print_config
from monai.metrics import DiceMetric
from monai.networks.nets import SwinUNETR
from monai.data import (
    DataLoader,
    CacheDataset,
    load_decathlon_datalist,
    decollate_batch,
)


print_config()


directory = "./model_saved"
root_dir = tempfile.mkdtemp() if directory is None else directory
print(f"模型保存路径: {root_dir}")

cls = 2  
patch_size = (96, 96, 96)  
batch_size = 2            
max_epochs = 10000        
eval_num = 500           


image_sizeX, image_sizeY, image_sizeZ = 512, 512, 512
slicer_index = 150
#['1_left_atrium', '2_left_aurcle', '3_left_ventriculus_snister', '4_right_atrium',
#           '5_right_ventriculus_dexter', '6_pulmonary_vein']
area_name = '4_right_atrium' 


train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(
        keys=["image", "label"],
        pixdim=(1.5, 1.5, 2.0),
        mode=("bilinear", "nearest"),
    ),
    ScaleIntensityRanged(
        keys=["image"],
        a_min=-175, a_max=250,
        b_min=0.0, b_max=1.0,
        clip=True,
    ),
    CropForegroundd(keys=["image", "label"], source_key="image"),
    ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(image_sizeX, image_sizeY, image_sizeZ)),
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=patch_size,
        pos=1, neg=1, num_samples=1,
        image_key="image", image_threshold=0
    ),
    RandFlipd(keys=["image", "label"], spatial_axis=[0], prob=0.10),
    RandFlipd(keys=["image", "label"], spatial_axis=[1], prob=0.10),
    RandFlipd(keys=["image", "label"], spatial_axis=[2], prob=0.10),
    RandRotate90d(keys=["image", "label"], prob=0.10, max_k=3),
    RandShiftIntensityd(keys=["image"], offsets=0.10, prob=0.50)
])

val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(
        keys=["image", "label"],
        pixdim=(1.5, 1.5, 2.0),
        mode=("bilinear", "nearest"),
    ),
    ScaleIntensityRanged(
        keys=["image"],
        a_min=-175, a_max=250,
        b_min=0.0, b_max=1.0,
        clip=True
    ),
    CropForegroundd(keys=["image", "label"], source_key="image"),
    ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(image_sizeX, image_sizeY, image_sizeZ)),
])


data_dir = "./dataset/"
split_json = f"dataset_train_{area_name}.json"
datasets = os.path.join(data_dir, split_json)
datalist = load_decathlon_datalist(datasets, True, "training")
val_files = load_decathlon_datalist(datasets, True, "validation")

train_ds = CacheDataset(data=datalist, transform=train_transforms, cache_num=24, cache_rate=1.0)
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

val_ds = CacheDataset(data=val_files, transform=val_transforms, cache_num=6, cache_rate=1.0)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SwinUNETR(
    img_size=patch_size,
    in_channels=1,
    out_channels=cls,
    feature_size=48,
    use_checkpoint=True,
).to(device)


try:
    weight = torch.load("./pretrained_model/model_swinvit.pt")
    model.load_from(weights=weight)
    print("已加载预训练 Swin UNETR 权重")
except:
    print("未找到预训练权重，随机初始化")

loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
post_label = AsDiscrete(to_onehot=cls)
post_pred = AsDiscrete(argmax=True, to_onehot=cls)
dice_metric = DiceMetric(include_background=True, reduction="mean")


def validation(epoch_iterator_val, global_step):
    model.eval()
    with torch.no_grad():
        for batch in epoch_iterator_val:
            val_inputs, val_labels = (batch["image"].to(device), batch["label"].to(device))
            val_outputs = sliding_window_inference(val_inputs, patch_size, 4, model)
            val_labels_convert = [post_label(v) for v in decollate_batch(val_labels)]
            val_output_convert = [post_pred(v) for v in decollate_batch(val_outputs)]
            dice_metric(y_pred=val_output_convert, y=val_labels_convert)
            epoch_iterator_val.set_description(f"验证中 (Step {global_step})")
        mean_dice_val = dice_metric.aggregate().item()
        dice_metric.reset()
    return mean_dice_val

def train_one_epoch(epoch, global_step, dice_val_best, global_step_best):
    model.train()
    epoch_loss = 0
    epoch_iterator = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} (loss=X.X)", dynamic_ncols=True)
    for step, batch in enumerate(epoch_iterator):
        x, y = (batch["image"].to(device), batch["label"].to(device))
        optimizer.zero_grad()
        logit_map = model(x)
        loss = loss_function(logit_map, y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        epoch_iterator.set_description(f"Epoch {epoch} ({step+1}/{len(train_loader)}) loss={loss.item():.5f}")
        

        if global_step % eval_num == 0 and global_step != 0:
            val_iterator = tqdm(val_loader, desc="验证", dynamic_ncols=True)
            dice_val = validation(val_iterator, global_step)
            if dice_val > dice_val_best:
                dice_val_best = dice_val
                global_step_best = global_step
                save_path = os.path.join(root_dir, f"best_model_{area_name}.pth")
                torch.save(model.state_dict(), save_path)
                print(f"新最佳模型已保存! Dice: {dice_val:.4f}")
        global_step += 1
    return global_step, dice_val_best, global_step_best


global_step = 0
dice_val_best = 0.0
global_step_best = 0

for epoch in range(1, max_epochs + 1):
    global_step, dice_val_best, global_step_best = train_one_epoch(
        epoch, global_step, dice_val_best, global_step_best
    )

print(f"训练完成! 最佳 Dice: {dice_val_best:.4f} 位于第 {global_step_best} 步")