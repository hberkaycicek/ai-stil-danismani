# 1 - KÜTÜPHANELER
import warnings  # istatistik testlerinin bilgi uyarılarını susturur
from collections import Counter, namedtuple  # sayaç; model tanımı
from itertools import combinations  # aday girdi grupları; işaret denemeleri

import numpy as np  # dizi hesapları
import pandas as pd  # tablo işlemleri
import matplotlib.pyplot as plt  # grafikler
import matplotlib.dates as mdates  # tarih ekseni
import statsmodels.api as sm  # HAC standart hatası (istatistik testleri)
from IPython.display import Markdown, display  # tablo ve yazı gösterir
from matplotlib.patches import Patch  # lejant kutusu
from matplotlib.ticker import FuncFormatter  # eksen sayı biçimi
from scipy import stats  # istatistik testleri
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge  # çözücünün sağlaması
from statsmodels.stats.diagnostic import acorr_ljungbox  # hatalar birbirini izliyor mu?
from threadpoolctl import threadpool_limits

threadpool_limits(1)  # matrisler küçük; tek iş parçacığı daha hızlı
pd.set_option("display.max_columns", 60, "display.width", 250)  # geniş tablolar kesilmeden görünsün
# tablo renklendirme (Styler.map) pandas 2.1 ile geldi
if tuple(int(x) for x in pd.__version__.split(".")[:2]) < (2, 1):
    raise ImportError(f"pandas 2.1 ya da üstü gerekir; kurulu sürüm {pd.__version__}.")
