import numpy as np
import cv2
import os
# img_h, img_w = 32, 32
img_h, img_w = 224, 224   # 根据自己数据集适当调整，影响不大

imgs_path = './data/tongue'
imgs_path_list = os.listdir(imgs_path)
len_ = len(imgs_path_list)

# 增量计算 mean/std，避免将所有图片拼成 4D 数组导致内存爆炸
mean_sum = np.zeros(3, dtype=np.float64)
std_sum = np.zeros(3, dtype=np.float64)
count = 0

for i, item in enumerate(imgs_path_list):
    img = cv2.imread(os.path.join(imgs_path, item))
    if img is None:
        continue
    img = cv2.resize(img, (img_w, img_h))
    img = img.astype(np.float32) / 255.
    # cv2 读取为 BGR，逐通道累加
    for ch in range(3):
        pixels = img[:, :, ch].ravel()
        mean_sum[ch] += np.mean(pixels)
        std_sum[ch] += np.std(pixels)
    count += 1
    print(i + 1, '/', len_)

means = (mean_sum / count).tolist()
stdevs = (std_sum / count).tolist()

# BGR --> RGB ， CV读取的需要转换，PIL读取的不用转换
means.reverse()
stdevs.reverse()
print("normMean = {}".format(means))
print("normStd = {}".format(stdevs))
