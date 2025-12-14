import sys
import os
import cv2
import glob
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.svm import SVR
from xgboost import XGBRegressor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTextEdit, QProgressBar,
    QTabWidget, QLineEdit, QFormLayout, QMessageBox, QComboBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap
import joblib
from scipy import stats


# ======================== 预处理线程 ========================
class PreprocessThread(QThread):
    progress_updated = pyqtSignal(int)
    log_updated = pyqtSignal(str)
    finished = pyqtSignal(str)

    def __init__(self, dataset_path, num_k, class_name, concentrations):
        super().__init__()
        self.dataset_path = dataset_path
        self.num_k = num_k
        self.class_name = class_name
        self.concentrations = concentrations

    def run(self):
        try:
            self.log_updated.emit("开始预处理...")
            clf = KMeans(n_clusters=self.num_k)
            features_list = []
            true = []

            total_images = sum([len(glob.glob(os.path.join(self.dataset_path, str(re), "*.JPG")))
                                for re in self.concentrations])
            current_image = 0

            for re in self.concentrations:
                path1 = os.path.join(self.dataset_path, str(re))
                pictures = glob.glob(os.path.join(path1, "*.JPG"))
                for pic in pictures:
                    matrix = cv2.imread(pic)
                    matrix = cv2.cvtColor(matrix, cv2.COLOR_BGR2RGB)
                    matrix = cv2.blur(matrix, (3, 3))
                    h, w, c = matrix.shape

                    # 特征工程
                    # 均值特征
                    m_R, m_G, m_B = np.mean(matrix, axis=(0, 1))
                    # 方差特征
                    std_R, std_G, std_B = np.std(matrix, axis=(0, 1))
                    # 分位数特征
                    q_R = np.percentile(matrix[:, :, 0], 50)  # 只取50%分位数
                    q_G = np.percentile(matrix[:, :, 1], 50)
                    q_B = np.percentile(matrix[:, :, 2], 50)

                    # KMeans特征（聚类数设为2，生成2个中心）
                    clf = KMeans(n_clusters=2)  # 修改聚类数
                    mm = np.reshape(matrix, (w * h * 3, 1))
                    clf.fit(mm)
                    centers = sorted(clf.cluster_centers_.flatten())

                    # 合并特征（共11个）
                    features = [
                        m_R, m_G, m_B,
                        std_R, std_G, std_B,
                        q_R, q_G, q_B,
                        *centers[:2]
                    ]

                    features_list.append(features)
                    true.append(re)

                    current_image += 1
                    self.progress_updated.emit(int(current_image / total_images * 100))

            # 保存数据
            data = np.column_stack([*zip(*features_list), true])
            save_path = os.path.join(os.getcwd(), "datasets", f'{self.class_name}_{self.num_k}_extended.csv')
            pd.DataFrame(data).to_csv(save_path, index=False, header=False)
            self.finished.emit(save_path)

            print("预处理特征样例:", features)

        except Exception as e:
            self.log_updated.emit(f"错误: {str(e)}")


# ======================== 预测线程 ========================
class PredictionThread(QThread):
    prediction_done = pyqtSignal(float)
    log_updated = pyqtSignal(str)

    def __init__(self, image_path, model, cluster_num=8, scaler=None):
        super().__init__()
        self.image_path = image_path
        self.model = model
        self.cluster_num = cluster_num
        self.scaler = scaler

    def run(self):
        try:
            self.log_updated.emit("处理图像中...")
            matrix = cv2.imread(self.image_path)
            if matrix is None:
                raise ValueError("无法加载图片")

            matrix = cv2.cvtColor(matrix, cv2.COLOR_BGR2RGB)
            matrix = cv2.blur(matrix, (3, 3))
            h, w, c = matrix.shape

            # 提取特征（与预处理一致）
            # 均值
            m_R, m_G, m_B = np.mean(matrix, axis=(0, 1))
            # 方差
            std_R, std_G, std_B = np.std(matrix, axis=(0, 1))
            # 中位数分位数（3）
            q_R = np.percentile(matrix[:, :, 0], 50)
            q_G = np.percentile(matrix[:, :, 1], 50)
            q_B = np.percentile(matrix[:, :, 2], 50)
            # KMeans
            clf = KMeans(n_clusters=2)
            mm = np.reshape(matrix, (w * h * 3, 1))
            clf.fit(mm)
            centers = sorted(clf.cluster_centers_.flatten())

            features = [
                m_R, m_G, m_B,
                std_R, std_G, std_B,
                q_R, q_G, q_B,
                *centers[:2]  # 聚类中心
            ]

            if self.scaler is not None:
                features = self.scaler.transform([features])

            prediction = self.model.predict(features)[0]
            self.prediction_done.emit(max(0, prediction))
            print("预测特征样例:", features)

        except Exception as e:
            self.log_updated.emit(f"致命错误: {str(e)}")
            self.prediction_done.emit(-1)  # 发送错误信号


# ======================== 主界面 ========================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model_dir = "saved_models"
        self.dataset_folder = ""
        self.data_file = ""
        self.models = []
        self.scaler = None
        self.init_ui()
        self.setup_prediction_tab()
        self.setStyleSheet("""
            QMainWindow { background-color: #f5f5f5; font-family: Arial; }
            QTextEdit { background-color: white; border: 1px solid #ddd; }
            QPushButton { padding: 8px; background-color: #4CAF50; color: white; border-radius: 4px; }
            QPushButton:hover { background-color: #45a049; }
            QLineEdit { padding: 5px; border: 1px solid #ddd; }
            QProgressBar { height: 20px; text-align: center; border-radius: 4px; }
            QProgressBar::chunk { background-color: #4CAF50; }
        """)

    def init_ui(self):
        self.setWindowTitle('Cr(VI) 检测系统')
        self.setGeometry(100, 100, 1000, 800)
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)
        self.setup_preprocess_tab()
        self.setup_training_tab()

    def setup_preprocess_tab(self):
        tab = QWidget()
        self.tab_widget.addTab(tab, "数据预处理")
        layout = QVBoxLayout(tab)
        # 参数输入
        form = QFormLayout()
        self.class_name_input = QLineEdit("Cr_CDS")
        self.k_input = QLineEdit("8")
        self.concentration_input = QLineEdit("0,2,4,8,6,10,12,14,16,18,20,22,24,26,28,30")
        form.addRow(QLabel("类别名称:"), self.class_name_input)
        form.addRow(QLabel("聚类数量 (K):"), self.k_input)
        form.addRow(QLabel("浓度列表:"), self.concentration_input)
        layout.addLayout(form)

        # 文件选择
        self.btn_select_folder = QPushButton("选择数据集文件夹")
        self.btn_select_folder.clicked.connect(self.select_folder)
        layout.addWidget(self.btn_select_folder)

        # 进度条
        self.pre_progress = QProgressBar()
        layout.addWidget(self.pre_progress)

        # 日志
        self.pre_log = QTextEdit()
        self.pre_log.setPlaceholderText("预处理日志...")
        layout.addWidget(self.pre_log)

        # 开始按钮
        self.btn_start_pre = QPushButton("开始预处理")
        self.btn_start_pre.clicked.connect(self.start_preprocessing)
        layout.addWidget(self.btn_start_pre)

    def setup_training_tab(self):
        tab = QWidget()
        self.tab_widget.addTab(tab, "模型训练")
        layout = QVBoxLayout(tab)
        # 参数输入
        form = QFormLayout()
        self.reg_concentration_input = QLineEdit("5,10,15,20,25,30,35,40,45,50")
        self.test_concentration_input = QLineEdit("5,15,25,35,45")
        form.addRow(QLabel("回归浓度:"), self.reg_concentration_input)
        form.addRow(QLabel("测试浓度:"), self.test_concentration_input)
        layout.addLayout(form)

        # 文件选择
        self.btn_select_file = QPushButton("选择CSV文件")
        self.btn_select_file.clicked.connect(self.select_file)
        layout.addWidget(self.btn_select_file)

        # 进度条
        self.train_progress = QProgressBar()
        layout.addWidget(self.train_progress)

        # 日志
        self.train_log = QTextEdit()
        self.train_log.setPlaceholderText("训练日志...")
        layout.addWidget(self.train_log)

        # 开始按钮
        self.btn_start_train = QPushButton("开始训练")
        self.btn_start_train.clicked.connect(self.start_training)
        layout.addWidget(self.btn_start_train)

    def setup_prediction_tab(self):
        tab = QWidget()
        self.tab_widget.addTab(tab, "浓度预测")
        layout = QVBoxLayout(tab)

        # 模型选择
        model_layout = QHBoxLayout()
        self.model_selector = QComboBox()
        self.model_selector.addItems(["Ridge", "XGBoost", "SVR", "Linear"])
        self.model_selector.currentIndexChanged.connect(self.load_model)
        model_layout.addWidget(QLabel("选择模型:"))
        model_layout.addWidget(self.model_selector)
        layout.addLayout(model_layout)

        # 图片选择
        img_layout = QVBoxLayout()
        self.btn_select_image = QPushButton("选择试纸图片")
        self.btn_select_image.clicked.connect(self.select_image)
        img_layout.addWidget(self.btn_select_image)

        self.image_preview = QLabel()
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setFixedSize(300, 200)
        img_layout.addWidget(self.image_preview)
        layout.addLayout(img_layout)

        # 结果显示
        self.result_label = QLabel("预测浓度: ")
        self.result_label.setStyleSheet("font-size: 18px; color: #2c3e50;")
        layout.addWidget(self.result_label)

        # 日志
        self.pred_log = QTextEdit()
        layout.addWidget(self.pred_log)

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择数据集文件夹")
        if folder:
            self.dataset_folder = folder
            self.pre_log.append(f"已选择文件夹: {folder}")

    def select_file(self):
        file, _ = QFileDialog.getOpenFileName(self, "选择CSV文件", "", "CSV Files (*.csv)")
        if file:
            self.data_file = file
            self.train_log.append(f"已选择文件: {file}")

    def start_preprocessing(self):
        if not self.dataset_folder:
            QMessageBox.warning(self, "警告", "请先选择数据集文件夹！")
            return

        try:
            concentrations = list(map(int, self.concentration_input.text().split(',')))
            self.pre_thread = PreprocessThread(
                self.dataset_folder,
                int(self.k_input.text()),
                self.class_name_input.text(),
                concentrations
            )
            self.pre_thread.progress_updated.connect(self.pre_progress.setValue)
            self.pre_thread.log_updated.connect(self.pre_log.append)
            self.pre_thread.finished.connect(lambda path: (
                self.pre_log.append(f"数据已保存至: {path}"),
                QMessageBox.information(self, "完成", "预处理成功！")
            ))
            self.pre_thread.start()
        except Exception as e:
            self.pre_log.append(f"错误: {str(e)}")

    def start_training(self):
        try:
            data = pd.read_csv(self.data_file, header=None).values
            X = data[:, :-1]  # 前11列是特征
            y = data[:, -1]  # 最后一列是目标
            # ...数据加载后...
            correlations = []
            for i in range(X.shape[1]):
                corr = np.corrcoef(X[:, i], y)[0, 1]  # 取相关系数矩阵的 [0,1] 元素
                correlations.append(corr)

            print("特征与目标变量的相关系数:", correlations)
            print(f"特征维度验证: {X.shape[1]} features")  # 应该输出11
            print(f"样例特征值:\n{X[0]}")
            import matplotlib.pyplot as plt
            plt.rcParams['font.sans-serif'] = ['SimHei']
            plt.rcParams['axes.unicode_minus'] = False
            for i in range(data.shape[1]):
                plt.figure(figsize=(8, 4))
                plt.hist(data[:, i], bins=20, edgecolor='k')
                plt.title(f"特征 {i} 的分布")
                plt.xlabel("值")
                plt.ylabel("频次")
                plt.show()
            if X.shape[1] != 11:
                raise ValueError(f"特征数量应为11，当前为{X.shape[1]}，请检查数据文件！")

            # 数据清洗
            z_scores = np.abs(stats.zscore(X))
            filtered = (z_scores < 3).all(axis=1)
            X_clean = X[filtered]
            y_clean = y[filtered]

            # 数据分割
            X_train, X_test, y_train, y_test = train_test_split(
                X_clean, y_clean, test_size=0.2, random_state=42
            )

            # 标准化
            self.scaler = StandardScaler().fit(X_train)
            X_train_scaled = self.scaler.transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            print("标准化后的特征样例（前5行）:")
            print(X_train_scaled[:5])
            print("特征均值:", self.scaler.mean_)
            print("特征方差:", self.scaler.var_)

            # 初始化模型
            models = [
                Ridge(alpha=0.1),  # 降低正则化强度
                SVR(kernel='rbf', C=1.0),  # 使用非线性核
                LinearRegression(),
                XGBRegressor(objective='reg:squarederror')
            ]

            # 训练和评估
            self.train_log.append("===== 模型性能 =====")
            for model in models:
                model.fit(X_train_scaled, y_train)
                if hasattr(model, 'coef_'):
                    self.train_log.append(
                        f"{model.__class__.__name__} 权重: {model.coef_}"
                    )
                    self.train_log.append(
                        f"{model.__class__.__name__} 截距: {model.intercept_}"
                    )
                y_pred = model.predict(X_test_scaled)
                score = r2_score(y_test, y_pred)
                self.train_log.append(
                    f"{model.__class__.__name__}: R²={score:.4f}"
                )
                # 保存模型
                model_dir = "saved_models"
                os.makedirs(model_dir, exist_ok=True)
                joblib.dump(model, os.path.join(self.model_dir, f"{model.__class__.__name__}.pkl"))
                joblib.dump(self.scaler, os.path.join(self.model_dir, "scaler.pkl"))

            QMessageBox.information(self, "完成", "训练完成！")

        except Exception as e:
            self.train_log.append(f"训练错误: {str(e)}")

    def load_model(self):
        """选择模型时自动加载"""
        try:
            model_dir = os.path.join(os.getcwd(), "saved_models")
            model_type = ["Ridge", "XGBRegressor", "SVR", "LinearRegression"][self.model_selector.currentIndex()]
            model_path = os.path.join(self.model_dir, f"{model_type}.pkl")

            if not os.path.exists(model_path):
                self.pred_log.append(f"错误: 模型文件 {model_type}.pkl 不存在！")
                QMessageBox.warning(self, "错误", f"未找到{model_type}模型文件")
                return

            self.scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
            self.current_model = joblib.load(model_path)
            self.pred_log.append(f"已加载模型: {model_type}")
            self.pred_log.append("------------------------")

            # 自动清除旧图片和结果
            if hasattr(self, 'current_image'):
                del self.current_image
            self.image_preview.clear()
            self.result_label.setText("预测浓度: ")

        except Exception as e:
            self.pred_log.append(f"加载标准化器失败: {str(e)}")
            self.pred_log.append(f"加载模型失败: {str(e)}")
            QMessageBox.critical(self, "错误", f"模型加载失败: {str(e)}")

    def select_image(self):
        """选择图片后自动预测"""
        file, _ = QFileDialog.getOpenFileName(self, "选择试纸图片", "", "Image Files (*.jpg *.jpeg *.png)")
        if file:
            # 检查模型是否加载
            if not hasattr(self, 'current_model'):
                QMessageBox.warning(self, "警告", "请先选择模型！")
                return

            # 加载并预览图片
            pixmap = QPixmap(file)
            if pixmap.isNull():
                QMessageBox.warning(self, "错误", "无法加载图片，请检查文件格式！")
                return

            self.current_image = file
            pixmap = pixmap.scaled(300, 200, Qt.KeepAspectRatio)
            self.image_preview.setPixmap(pixmap)
            self.predict_concentration(file)  # 自动触发预测

    def predict_concentration(self, image_path):
        if not hasattr(self, 'current_model'):
            QMessageBox.warning(self, "错误", "请先加载模型")
            return

        self.scaler = joblib.load(os.path.join(self.model_dir, "scaler.pkl"))

        self.pred_thread = PredictionThread(
            image_path,
            self.current_model,
            scaler=self.scaler
        )
        self.pred_thread.prediction_done.connect(self.show_result)
        self.pred_thread.log_updated.connect(self.pred_log.append)
        self.pred_thread.start()

    def show_result(self, value):
        value = max(0, value)  # 负值归零
        self.result_label.setText(f"预测浓度: {value:.2f} μg/L")
        self.pred_log.append("预测完成！")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())