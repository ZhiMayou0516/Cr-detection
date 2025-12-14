
import numpy as np
# from skimage import io, color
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

uu = 11

train = pd.read_csv(root + "/datasets/"+'drinkingwater_withoutCDs_8_sort.csv',header = None)
train = np.array(train)
regression = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]#regression concentration
remove = [10, 20, 30, 40, 50]#concentration of test data[20, 28, 52,32,40,8]

pp = []
for re in remove:
    pp.append(train[train[:,uu] == re][2,:])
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



model_LinearRegression = linear_model.LinearRegression()
from sklearn.svm import SVR
model_svr = SVR(kernel ="linear" ,degree=2,  C = 25 )
# xg_reg = xgb.XGBRegressor(max_depth=10,
#                         learning_rate=1,
#                         n_estimators=2000,
#                         objective='reg:linear',
#                         booster='gblinear',
#                         # gamma=0.0,
#                         min_child_weight=3,
#                         num_boost_round=20000,)
                        # subsample=0.9,
                        # colsample_bytree=1)
                        # reg_alpha=0.8,
                        # reg_lambda=1.0,)
xg_reg = xgb.XGBRegressor(max_depth=10,
                        learning_rate=0.1,
                        n_estimators=2000,
                        objective='reg:linear',
                        booster='gblinear',
                        gamma=0.01,
                        min_child_weight=3,
                        num_boost_round=20000,)
# xg_reg = xgb.XGBRegressor(max_depth=50,
#                         learning_rate=1,
#                         n_estimators=50000,
#                         objective='reg:linear',
#                         booster='gblinear',
#                         gamma=0.01,
#                         min_child_weight=3,
#                         num_boost_round=2000,)

# xg_reg = xgb.XGBRegressor(
#                         learning_rate=1,
#                         objective='reg:linear',
#                         booster='gblinear',)

mdoel_Ridge=Ridge(alpha=5)
# xg_reg=Ridge(alpha=0.12)
model_svr = SVR(kernel ="linear" ,degree=3,  C = 20)
mm = [mdoel_Ridge,xg_reg,model_svr,model_LinearRegression]
# mm = [xg_reg]
var = experiment_mean_r2(mm,X,y,tt_x, tt_y, 10, F = True)


print("finish")


