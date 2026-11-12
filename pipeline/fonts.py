"""Configure a local font for Chinese labels when one is available."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ft2font import FT2Font
from IPython.display import display, Image as DisplayImage

def load_chinese_font():
    candidates=([str(Path(CHINESE_FONT_PATH))] if CHINESE_FONT_PATH else [])+fm.findSystemFonts()
    order=['NotoSansCJKsc','NotoSansCJK','msyh','simhei','NotoSansSC']
    candidates=sorted(dict.fromkeys(candidates),key=lambda p: -1 if CHINESE_FONT_PATH and p==str(Path(CHINESE_FONT_PATH)) else next((i for i,x in enumerate(order) if x.lower() in p.lower()),99))
    for path in candidates:
        try:
            if all(ord(ch) in FT2Font(path).get_charmap() for ch in '前翅中室后顶区蝶鳞片准确率验证'):
                fm.fontManager.addfont(path)
                name=fm.FontProperties(fname=path).get_name()
                plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':[name,'DejaVu Sans'],
                                     'axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42})
                return name,path
        except (OSError,RuntimeError):
            continue
    raise RuntimeError('No suitable Chinese font found; set CHINESE_FONT_PATH to a CJK font file.')

FONT_NAME,FONT_PATH=load_chinese_font()
CN_FONT=fm.FontProperties(fname=FONT_PATH)
