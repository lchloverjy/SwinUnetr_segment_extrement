import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import glob
import torch
import numpy as np
from monai.config import print_config
from monai.networks.nets import SwinUNETR
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRanged,
    CropForegroundd,
    Invertd,
    AsDiscreted,
    SaveImaged,
    EnsureTyped,
)
from monai.data import DataLoader, Dataset, decollate_batch


MODEL_PATH = "./save_model/best_metric_model_2_left_aurcle0.871486485004425.pth"

INPUT_FOLDER = r"./dataset/imagesTs"

OUTPUT_DIR = "./inference_results_LAA_predict_10"

TARGET_SPACING = (1.5, 1.5, 2.0)
NORM_PARAMS = dict(a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True)
ROI_SIZE = (96, 96, 96)

def main():
    print_config()
    os.makedirs(OUTPUT_DIR, exist_ok=True)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images = sorted(glob.glob(os.path.join(INPUT_FOLDER, "*.nii.gz")))

    if len(images) == 0:
        print(f"❌ 错误：在 {INPUT_FOLDER} 下没有找到 .nii.gz 文件。")
        return

    test_files = [{"image": img} for img in images]
    print(f"📄 找到 {len(test_files)} 个待预测病例。")


    pre_transforms = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=TARGET_SPACING, mode="bilinear"),
        ScaleIntensityRanged(keys=["image"], **NORM_PARAMS),
        CropForegroundd(keys=["image"], source_key="image"),
        EnsureTyped(keys=["image"], device=device, track_meta=True),
    ])


    post_transforms = Compose([
        Invertd(
            keys="pred",
            transform=pre_transforms,
            orig_keys="image",
        
            nearest_interp=False,
            to_tensor=True,
        ),
        AsDiscreted(keys="pred", argmax=True),
        SaveImaged(
            keys="pred",
       
            output_dir=OUTPUT_DIR,
            output_postfix="seg",
            resample=False,
            separate_folder=False
        ),
    ])


    test_ds = Dataset(data=test_files, transform=pre_transforms)
    test_loader = DataLoader(test_ds, batch_size=1, num_workers=0)


    model = SwinUNETR(
        img_size=ROI_SIZE,  # 确保加上 img_size，虽然有时不是必须，但加上更稳妥
        in_channels=1,
        out_channels=2,
        feature_size=48,
        use_checkpoint=True,
    ).to(device)


    if os.path.exists(MODEL_PATH):
        try:
            state_dict = torch.load(MODEL_PATH, map_location=device)
            model.load_state_dict(state_dict)
  
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return
    else:
        print(f"❌ 找不到模型文件: {MODEL_PATH}")
        return

    model.eval()



    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            try:
                img_name = batch["image"].meta["filename_or_obj"][0].split(os.sep)[-1]
            except Exception:
              
                img_name = f"case_{i}.nii.gz"

            print(f"[{i + 1}/{len(test_files)}] Processing: {img_name}")

            test_inputs = batch["image"].to(device)

        
            test_outputs = sliding_window_inference(
                inputs=test_inputs,
                roi_size=ROI_SIZE,
                sw_batch_size=4,
                predictor=model,
                overlap=0.5
            )

            batch["pred"] = test_outputs

       
            post_batch = [post_transforms(i) for i in decollate_batch(batch)]


    print(f"📂 分割结果已保存至: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()