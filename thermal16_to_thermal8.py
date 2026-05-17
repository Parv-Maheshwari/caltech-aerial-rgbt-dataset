import argparse
import os

import cv2
import numpy as np
import pandas as pd
from utils.rectifier import StereoRectifier
from utils.autoscale import raw16bit_to_32FC_autoScale
import tqdm

from joblib import Parallel, delayed

import yaml
def synchronize_df(thermal_sync_csv):
    sync_df = pd.read_csv(thermal_sync_csv)
    sync_df.rename(columns={'filename': 'thermal_filepath'}, inplace=True)
    return sync_df


def process_thermal16(thermal_img_path):
    # import pdb; pdb.set_trace()  # Debugging line to inspect the thermal image path
    thermal_img = cv2.imread(thermal_img_path, -1)
    # eo_img = cv2.imread(eo_img_path, 1)

    # H, W, C = eo_img.shape
    # tH, tW = thermal_img.shape

    thermal_img_normalized = raw16bit_to_32FC_autoScale(
        thermal_img, [np.percentile(thermal_img, 2), np.percentile(thermal_img, 98)])
    thermal_img_normalized = np.stack([thermal_img_normalized] * 3, axis=2)

    # pad_w = int((W - tW) / 2)
    # pad_h = int((H - tH) / 2)
    # thermal_img = cv2.copyMakeBorder(thermal_img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, None, 0)
    # thermal_img_normalized = cv2.copyMakeBorder(
    #     thermal_img_normalized, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, None, 0)

    return thermal_img_normalized


def stereo_rectify_helper(thermal_img_path, output_dir, rotate180=False):
    # Create directories
    thermal8_dir = os.path.join(output_dir, pair_type, 'thermal8')

    os.makedirs(thermal8_dir, exist_ok=True)

    # Process image pair
    thermal_img_normalized = process_thermal16(thermal_img_path)

    if rotate180:
        eo_img_rect = cv2.rotate(eo_img_rect, cv2.ROTATE_180)
        thermal_img_rect = cv2.rotate(thermal_img_rect, cv2.ROTATE_180)
        thermal_img_normalized_rect = cv2.rotate(thermal_img_normalized_rect, cv2.ROTATE_180)

    thermal8_save_path = os.path.join(thermal8_dir, os.path.basename(thermal_img_path).replace('.tiff', '.png'))
    cv2.imwrite(thermal8_save_path, thermal_img_normalized_rect)


def stereo_rectify_df(data_dir, sync_df, output_dir, rotate180=False):
    for idx, row in tqdm.tqdm(sync_df.iterrows(), total=len(sync_df)):
        thermal_img_path = os.path.join(data_dir, '/'.join(row['thermal_filepath'].split('/')[1:]))

        thermal8_dir = os.path.join(output_dir, "thermal_color", 'thermal8')

        os.makedirs(thermal8_dir, exist_ok=True)

        # Process image pair
        thermal_img_normalized = process_thermal16(thermal_img_path)

        if rotate180:
            thermal_img_normalized = cv2.rotate(thermal_img_normalized, cv2.ROTATE_180)
        
        thermal8_save_path = os.path.join(thermal8_dir, os.path.basename(thermal_img_path).replace('.tiff', '.png'))
        cv2.imwrite(thermal8_save_path, thermal_img_normalized)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, help='Must contain data_dir/traj/csv/*.csv')
    parser.add_argument('--sequence_yaml', type=str, required=True)
    parser.add_argument('--rotate180', action='store_true')

    # parser.add_argument('--output_dir', type=str, required=True)
    args = parser.parse_args()
    print(args)


    traj_list = yaml.safe_load(open(args.sequence_yaml, 'r'))['traj_list']

    for traj, traj_info in traj_list.items():
        if 'thermal_only' in traj_info and traj_info['thermal_only']:
            print(f"Processing {traj} as it is thermal only.")
            csv_dir = os.path.join(args.data_dir,traj, 'csv')

            thermal_sync_csv = os.path.join(csv_dir, "_boson_thermal_image_raw.csv")

            sync_df = synchronize_df(thermal_sync_csv)

            n_jobs = 1
            results = Parallel(n_jobs=n_jobs)(delayed(stereo_rectify_df)(
                os.path.join(args.data_dir,traj),
                df,
                os.path.join(args.data_dir,traj),
                rotate180=args.rotate180
            )
                for df in np.array_split(sync_df, n_jobs)
            )
