import os
import subprocess
import re

# 输入和输出路径
input_dir = r"F:\ADNI\PredictionAD\data_collect\sort_PET_Aβ"
output_dir = r"F:\ADNI\PredictionAD\ADNI-MultiPredict\data\processed\PET_Aβ_Nii"
os.makedirs(output_dir, exist_ok=True)


def run_dcm2niix(dicom_folder, out_path, filename):
    """
    调用 dcm2niix 转换 dicom -> nii.gz
    """
    cmd = [
        "dcm2niix",
        "-z", "y",  # 压缩成 nii.gz
        "-f", filename,  # 输出文件名
        "-o", out_path,  # 输出目录
        dicom_folder  # 输入 DICOM 文件夹
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


# 遍历 sort_PET_FDG 目录
for ptid in os.listdir(input_dir):
    ptid_path = os.path.join(input_dir, ptid)
    if not os.path.isdir(ptid_path):
        continue

    # 遍历模态目录 (例如 ADNI_Brain_PET__Raw_FDG / 30_min_3D_FDG_-_Iter_Brain_Mode)
    for modality in os.listdir(ptid_path):
        modality_path = os.path.join(ptid_path, modality)
        if not os.path.isdir(modality_path):
            continue

        # 日期目录 (如 2013-03-07_08_14_14.0)
        for date_dir in os.listdir(modality_path):
            date_path = os.path.join(modality_path, date_dir)
            if not os.path.isdir(date_path):
                continue

            # 提取日期（只取 YYYY-MM-DD）
            match = re.match(r"(\d{4}-\d{2}-\d{2})", date_dir)
            if match:
                date_str = match.group(1)
            else:
                date_str = date_dir  # 如果没匹配到，就保留原始名字

            # 最内层 (DICOM 文件夹，例如 I363184)
            for scan_dir in os.listdir(date_path):
                scan_path = os.path.join(date_path, scan_dir)
                if not os.path.isdir(scan_path):
                    continue

                # 构造输出文件名
                filename = f"{ptid}_{date_str}_{modality}"
                print(f"Converting {scan_path} -> {filename}.nii.gz")

                # 调用 dcm2niix
                run_dcm2niix(scan_path, output_dir, filename)

print("✅ 所有 PET DICOM 已转换完成！")
