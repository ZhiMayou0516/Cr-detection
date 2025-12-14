
import cv2
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random
from skimage import io, color
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
import xgboost as xgb,numpy as np
from sklearn.metrics import mean_squared_error
from xgboost import plot_importance
from tqdm import tqdm
import os

root = os.getcwd()
num_k = 8

class_name = "drinkingwater_withoutCDs"
Rodamine_y = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50] # regression
path = root  + "/datasets/" + '/{}/'.format(class_name)
print("path",path)
clf = KMeans(n_clusters=num_k)

a_0,a_1,a_2, a_3,a_4,a_5,a_6,a_7 = [],[],[],[],[],[],[],[]
R, G, B, true = [], [], [], []#matrix mean

print('begin.............')
for re in tqdm(Rodamine_y):
    s = str(re)
    path1 = path + s + '/'
    picture = glob.glob(path1 +"*.jpg")
    l = len(picture)
    for i in range(l):
        gg = []
        matrix = cv2.imread(picture[i])
        matrix = cv2.cvtColor(matrix, cv2.COLOR_BGR2RGB)
        h,w,c = matrix.shape
        #matrix = cv2.blur(matrix,(3,3))
        mm = np.reshape(matrix,(w*h*3,1))
        clf.fit(mm)
        center = clf.cluster_centers_
        m_R = np.mean(matrix[:,:,0])
        m_G = np.mean(matrix[:,:,1])
        m_B = np.mean(matrix[:,:,2])
        R.append(m_R)
        G.append(m_G)
        B.append(m_B)
        gg.append(center[0][0])
        gg.append(center[1][0])
        gg.append(center[2][0])
        gg.append(center[3][0])
        gg.append(center[4][0])
        gg.append(center[5][0])
        gg.append(center[6][0])
        gg.append(center[7][0])
        gg.sort()
        a_0.append(gg[0])
        a_1.append(gg[1])
        a_2.append(gg[2])
        a_3.append(gg[3])
        a_4.append(gg[4])
        a_5.append(gg[5])
        a_6.append(gg[6])
        a_7.append(gg[7])
        true.append(re)

data = []
for x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12 in zip(R, G, B, a_0,a_1,a_2,a_3,a_4,a_5,a_6,a_7 ,true):#
    data.append([x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12  ])#,x11,x12
data = np.array(data)
save_train = pd.DataFrame(data)
save_train.to_csv(root +"/datasets" + '/{}_{}_sort.csv'.format(class_name, num_k),index=False,header=False)
