import os
import glob
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
from tqdm import tqdm
import logging

logger = logging.getLogger("radiomics")
logger.setLevel(logging.ERROR)


def main():

    image_dir = r"G:\shijie_data\yingxiang_data\3D_data\3D_data"
    mask_dir = "inference_results_RA_first"
    output_file = "./radiomics_features_first_RA.csv"

    extractor = featureextractor.RadiomicsFeatureExtractor()

    extractor.enableFeatureClassByName("firstorder")
    extractor.enableFeatureClassByName("shape")  
    extractor.enableFeatureClassByName("glcm")
    extractor.enableFeatureClassByName("glrlm")
    extractor.enableFeatureClassByName("glszm")
    extractor.enableFeatureClassByName("gldm")
    extractor.enableFeatureClassByName("ngtdm")  


    extractor.settings["binWidth"] = 25


    extractor.settings["resampledPixelSpacing"] = [1.0, 1.0, 1.0]
    extractor.settings["interpolator"] = sitk.sitkBSpline  
    extractor.settings["resamplingInterpolator"] = sitk.sitkNearestNeighbor 


    extractor.settings["correctMask"] = True 
    extractor.settings["label"] = 1  

   

    print(f"Start extracting features from: {image_dir}")
    print(f"Mask source: {mask_dir}")

    feature_list = []
    mask_files = sorted(glob.glob(os.path.join(mask_dir, "*_seg.nii*")))

    if not mask_files:
        print("Error: No mask files found!")
        return

    for mask_path in tqdm(mask_files):
        try:
            mask_name = os.path.basename(mask_path)
       
            image_name = mask_name.replace("_seg", "")
            image_path = os.path.join(image_dir, image_name)

            if not os.path.exists(image_path):
       
                if image_name.endswith(".gz"):
                    alt_name = image_name[:-3]
                    alt_path = os.path.join(image_dir, alt_name)
                    if os.path.exists(alt_path):
                        image_path = alt_path
                    else:
                        print(f"Skip: Image not found for {mask_name}")
                        continue
                else:
                    print(f"Skip: Image not found for {mask_name}")
                    continue


            features = extractor.execute(image_path, mask_path)

       
            features_dict = dict(features)

            clean_dict = {k: v for k, v in features_dict.items() if not k.startswith("general_")}
            clean_dict["filename"] = image_name

            feature_list.append(clean_dict)

        except Exception as e:
            print(f"Error processing {mask_name}: {e}")

    if feature_list:
        df = pd.DataFrame(feature_list)

        cols = ["filename"] + [c for c in df.columns if c != "filename"]
        df = df[cols]
        df.to_csv(output_file, index=False)
        print(f"\nSuccess! Extracted {df.shape[1] - 1} features from {df.shape[0]} samples.")
        print(f"File saved to: {output_file}")
    else:
        print("Failed to extract any features.")


if __name__ == "__main__":
    main()