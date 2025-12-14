
import numpy as np
from skimage import io, color
import pandas as pd
from sklearn.model_selection import KFold
import xgboost as xgb
import matplotlib
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn import linear_model
from sklearn import svm
import os
import sys
sys.path.append('.\\') 
from utils.utils import experiment_mean_r2

root = os.getcwd()
uu = 5

train = pd.read_csv(root + "/datasets/"+'Cr_CDS_2_sort.csv',header = None)
train = np.array(train)
regression = [0,2,4,8,6,10,12,14,16,18,20,22,24,26,28,30]#regression concentration
remove = [4,8,12,16,20,24,28]#concentration of test data

pp = []
for re in remove:
    pp.append(train[train[:,uu] == re][0,:]) 
    train = train[train[:,uu] != re]  
pp = np.vstack(pp)

all = []
for rr in regression:
    if rr not in remove:
        tt = train[train[:,uu] == rr]
        all.append(tt)
train = np.vstack(all)
X, y =train[:,:uu], train[:,uu]#train datasets
tt_x, tt_y = pp[:,:uu], pp[:,uu]#test datasets


model_LinearRegression = linear_model.LinearRegression(normalize= True)  
xg_reg = xgb.XGBRegressor(max_depth=30,
                        learning_rate=1, #50 1 400
                        n_estimators=400,
                        objective='reg:linear', # 此默认参数与 XGBClassifier 不同 reg:logistic linear objective=reg:tweedie
                        booster='gblinear',
                        gamma=0.0,
                        min_child_weight=5,
                        num_boost_round=2000,
                        subsample=0.8,
                        colsample_bytree=1,
                        reg_alpha=0.8,
                        reg_lambda=1.0,)
mdoel_Ridge=Ridge(alpha=0.1)
model_svr = SVR(kernel ="linear" ,degree=2,  C = 25 )
mm = [mdoel_Ridge,xg_reg,model_svr,model_LinearRegression]
var = experiment_mean_r2(mm,X,y,tt_x, tt_y, 5, F = True)


print("finish")


