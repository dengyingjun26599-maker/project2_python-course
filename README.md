# 鸢尾花分类器可视化 · Project 2

使用 Matplotlib 展示分类器如何根据花瓣测量值判断鸢尾花的品种。项目先比较逻辑回归与随机森林的二维预测，再用三维视图观察逻辑回归的决策平面，以及模型在哪些位置最难区分两个品种。

## 运行

在仓库根目录打开终端。以下命令适用于 Windows PowerShell，项目已在 Python 3.14 下验证。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --completed
```

已有安装好依赖的虚拟环境时，只需运行最后一行。Iris 数据随 scikit-learn 提供。运行结束后，终端应打印 7 行 `SAVED` 和 `Unfinished plotting calls: 0`。图片保存在 `outputs/` 中，可用 `--out outputs-check` 指定另一个输出目录。

## 任务、源码与结果图

[main.py](main.py) 负责加载数据、训练模型和保存图片。[tasks.py](tasks.py) 中的 `Task #1` 到 `Task #4` 标记对应下表，保留的 TODO A–D 标记对应四个已完成的必做函数。

| 任务 | 绘图函数 | 结果图 |
| --- | --- | --- |
| 1A · 在预测区域上叠加真实花朵 | `plot_regions` | [逻辑回归](outputs/logistic_regions.png) · [随机森林](outputs/forest_regions.png) |
| 1B · 分品种显示预测概率 | `plot_probabilities` | [逻辑回归](outputs/logistic_probabilities.png) · [随机森林](outputs/forest_probabilities.png) |
| 2 · 画出两个品种等概率的平面 | `plot_boundary_3d` | [三维决策面](outputs/boundary_3d.png) |
| 3 · 在三维空间展示 virginica 的概率 | `plot_probability_3d` | [三维概率图](outputs/probability_3d.png) |
| 4 · 找出决策面附近难以区分的区域 | `plot_uncertainty_3d` | [不确定区域](outputs/uncertainty_3d.png) |

## 如何读图

**任务 1** 使用花瓣长度和花瓣宽度（cm）区分三个品种。两个模型共用同一次分层划分（105 个训练样本，45 个验证样本，随机种子 42），标准化参数由训练集计算。分类区域图的底色表示模型预测，散点表示实测样本的品种。每张概率图用同一条 0–1 色标展示三个品种的概率。

| 模型 | 验证集预测正确数 | 验证准确率 |
| --- | --- | --- |
| 逻辑回归 | 41 / 45 | 91.1% |
| 随机森林 | 43 / 45 | 95.6% |

**任务 2 和 3** 使用全部 100 个 versicolor 和 virginica 样本，按萼片宽度、花瓣长度、花瓣宽度（cm）拟合二分类逻辑回归。决策面上的 `P(virginica) = 0.5`。概率图中每个网格点表示一组输入，颜色表示模型在该位置预测的概率。

**任务 4** 在相同视角下叠加决策面和满足 `0.4 ≤ P(virginica) ≤ 0.6` 的网格点。在本次采样的 1,215 个位置中，77 个落在这个区间，沿分界面形成一层薄带。
