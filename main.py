## 1 - Kütüphaneler

# 1 - KÜTÜPHANELER
import io  # slayt resimleri bellekte tutulur
import warnings  # istatistik testlerinin bilgi uyarılarını susturur
from collections import Counter, namedtuple  # sayaç; model tanımı
from itertools import combinations  # aday girdi grupları; işaret denemeleri

import numpy as np  # dizi hesapları
import pandas as pd  # tablo işlemleri
import matplotlib.pyplot as plt  # grafikler
import matplotlib.dates as mdates  # tarih ekseni
import statsmodels.api as sm  # HAC standart hatası (istatistik testleri)
from IPython.display import Image, Markdown, display  # tablo, yazı ve slayt gösterir
from matplotlib import font_manager, patheffects  # slaytların yazı tipi ve yazı çerçevesi
from matplotlib.backends.backend_pdf import PdfPages  # slaytları PDF'e kaydeder
from matplotlib.lines import Line2D  # lejant çizgisi
from matplotlib.patches import Patch  # lejant kutusu
from matplotlib.text import Text  # slayt yazıları
from matplotlib.ticker import FuncFormatter, MultipleLocator  # eksen sayı biçimi ve aralığı
from pandas.io.formats.style import Styler  # tablo renklendirme
from scipy import stats  # istatistik testleri
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge  # çözücünün sağlaması
from statsmodels.stats.diagnostic import acorr_ljungbox  # hatalar birbirini izliyor mu?
from threadpoolctl import threadpool_limits

threadpool_limits(1)  # matrisler küçük; tek iş parçacığı daha hızlı
pd.set_option("display.max_columns", 60, "display.width", 250)  # geniş tablolar kesilmeden görünsün
if tuple(int(x) for x in pd.__version__.split(".")[:2]) < (1, 4):
    raise ImportError(f"pandas 1.4 ya da üstü gerekir; kurulu sürüm {pd.__version__}.")
if not hasattr(Styler, "map"):  # tablo renklendirmenin adı pandas 2.1'den önce applymap idi
    Styler.map = Styler.applymap
