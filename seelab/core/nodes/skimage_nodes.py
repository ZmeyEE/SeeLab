"""scikit-image and perceptual-hash nodes: classic algorithms that OpenCV lacks or makes hard to use.

    SlicNode         SLIC superpixels (cut the image into small blocks of similar color and position)
    FelzenszwalbNode Felzenszwalb graph segmentation
    LBPNode          local binary patterns (texture feature map)
    FrangiNode       Frangi ridge / vessel filter (thin structures)
    HOGNode2         HOG histogram-of-oriented-gradients visualization
    ImageHashNode    perceptual hashes (pHash, aHash, dHash, wHash) to compare the similarity of two images
Need the scikit-image and imagehash packages (pip install scikit-image imagehash); when a package is missing only that node reports an error.
"""
import cv2
import numpy as np

from ..node import Node, register
from ..params import Param
from .util import bgr, gray, grow, shrink, to_u8
from ..i18n import T


def _rgb(img):
    return cv2.cvtColor(bgr(img), cv2.COLOR_BGR2RGB)


@register
class SlicNode(Node):
    TYPE = "slic"
    REQUIRES = ('skimage',)
    TITLE = "SLIC 超像素"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("skimage", "slic", "superpixel", "segmentation", "超像素", "分割", "區塊")
    DESC = "把影像切成顏色與位置相近的小塊；輸出邊界疊圖與每塊取平均色的結果"
    OUTPUTS = (("邊界疊圖", "image"), ("平均色", "image"))
    PARAMS = (
        Param("n", "區塊數", "int", 200, 10, 5000, 10),
        Param("compactness", "緊密度（越大越方正）", "float", 10.0, 0.1, 100.0, 1.0),
        Param("max_side", "處理時最長邊（px，0＝不縮小）", "int", 800, 0, 8000, 80),
    )

    def process(self, inputs):
        from skimage.color import label2rgb
        from skimage.segmentation import mark_boundaries, slic
        rgb = _rgb(inputs[0])
        small, size = shrink(rgb, self.params["max_side"])          # SLIC time grows with the pixel count; label on a small copy, then bring the labels back
        labels = grow(slic(small, n_segments=self.params["n"], compactness=self.params["compactness"], start_label=1), size, nearest=True)
        edges = (mark_boundaries(rgb, labels, color=(1, 1, 0)) * 255).astype(np.uint8)
        avg = (label2rgb(labels, rgb, kind="avg") * 255).astype(np.uint8)
        self.info = {"text": T("{0} 個區塊", labels.max())}
        return cv2.cvtColor(edges, cv2.COLOR_RGB2BGR), cv2.cvtColor(avg, cv2.COLOR_RGB2BGR)


@register
class FelzenszwalbNode(Node):
    TYPE = "felzenszwalb"
    REQUIRES = ('skimage',)
    TITLE = "Felzenszwalb 圖分割"
    CATEGORY = "輪廓與形狀"
    KEYWORDS = ("skimage", "felzenszwalb", "graph", "segmentation", "圖分割", "區域分割")
    DESC = "依顏色相似度合併相鄰像素；scale 越大區塊越大"
    PARAMS = (
        Param("scale", "scale", "float", 100.0, 1.0, 2000.0, 10.0),
        Param("sigma", "sigma（先模糊）", "float", 0.8, 0.0, 5.0, 0.1),
        Param("min_size", "最小區塊 (px)", "int", 50, 1, 10000, 10),
        Param("max_side", "處理時最長邊（px，0＝不縮小）", "int", 640, 0, 8000, 80),
    )

    def process(self, inputs):
        from skimage.color import label2rgb
        from skimage.segmentation import felzenszwalb
        rgb = _rgb(inputs[0])
        p = self.params
        small, size = shrink(rgb, p["max_side"])                      # 43 s at 4K without shrinking; min_size is in pixels of the small copy
        labels = grow(felzenszwalb(small, scale=p["scale"], sigma=p["sigma"], min_size=p["min_size"]), size, nearest=True)
        self.info = {"text": T("{0} 個區塊", labels.max() + 1)}
        return cv2.cvtColor((label2rgb(labels, rgb, kind="avg") * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


@register
class LBPNode(Node):
    TYPE = "lbp"
    REQUIRES = ('skimage',)
    TITLE = "LBP 紋理"
    CATEGORY = "特徵"
    KEYWORDS = ("skimage", "lbp", "local binary pattern", "texture", "紋理", "材質")
    DESC = "局部二值模式：每個像素與鄰居比大小編碼成數字，常用於紋理分類與人臉辨識"
    OUTPUTS = (("紋理圖", "image"),)
    PARAMS = (
        Param("points", "鄰居數 P", "int", 8, 4, 24),
        Param("radius", "半徑 R", "int", 1, 1, 8),
        Param("method", "編碼方式", "choice", "uniform", choices=("default", "uniform", "ror", "var")),
    )

    def process(self, inputs):
        from skimage.feature import local_binary_pattern
        p = self.params
        return to_u8(local_binary_pattern(gray(inputs[0]), p["points"], p["radius"], p["method"]))


@register
class FrangiNode(Node):
    TYPE = "frangi"
    REQUIRES = ('skimage',)
    TITLE = "Frangi 脊線濾波"
    CATEGORY = "邊緣"
    KEYWORDS = ("skimage", "frangi", "ridge", "vessel", "crack", "細長", "裂縫", "血管", "葉脈")
    DESC = "增強細長結構（裂縫、血管、葉脈、導線）；black 勾選時找暗色細線"
    OUTPUTS = (("脊線", "image"),)
    PARAMS = (
        Param("black", "找暗色細線（否則找亮色）", "bool", True),
        Param("sigma_max", "最大線寬 sigma", "float", 3.0, 1.0, 10.0, 0.5),
        Param("max_side", "處理時最長邊（px，0＝不縮小）", "int", 960, 0, 8000, 80),
    )

    def process(self, inputs):
        from skimage.filters import frangi
        p = self.params
        g, size = shrink(gray(inputs[0]).astype(np.float32) / 255, p["max_side"])   # line width sigma is in pixels of the small copy
        return grow(to_u8(frangi(g, sigmas=np.arange(1, p["sigma_max"] + 0.01, 1.0), black_ridges=p["black"])), size)


@register
class SkHOGNode(Node):
    TYPE = "hogviz"
    REQUIRES = ('skimage',)
    TITLE = "HOG 梯度方向圖"
    CATEGORY = "特徵"
    KEYWORDS = ("skimage", "hog", "histogram of oriented gradients", "梯度方向", "特徵視覺化")
    DESC = "把影像切成格子，每格畫出主要邊緣方向；看辨識用的 HOG 特徵長什麼樣"
    OUTPUTS = (("HOG 圖", "image"),)
    PARAMS = (Param("cell", "格子大小 (px)", "int", 16, 4, 64, 4),)

    def process(self, inputs):
        from skimage.feature import hog
        g = gray(inputs[0])
        h, w = g.shape
        s = min(1.0, 320 / max(w, 1))                         # HOG visualization is slow; shrink to at most 320 px wide first
        g = cv2.resize(g, None, fx=s, fy=s)
        _, viz = hog(g, orientations=9, pixels_per_cell=(self.params["cell"],) * 2, cells_per_block=(2, 2), visualize=True)
        return to_u8(viz)


@register
class ImageHashNode(Node):
    TYPE = "imagehash"
    REQUIRES = ('imagehash',)
    TITLE = "感知雜湊相似度"
    CATEGORY = "運算"
    KEYWORDS = ("imagehash", "phash", "ahash", "dhash", "whash", "perceptual hash", "相似", "重複圖片", "雜湊")
    DESC = "兩張圖的感知雜湊漢明距離（0 = 幾乎相同）；縮放、輕微壓縮與亮度變化下仍穩定"
    INPUTS = (("影像 A", "image"), ("影像 B", "image"))
    OUTPUTS = (("距離", "value"),)
    REQUIRED = 2
    PARAMS = (
        Param("algo", "演算法", "choice", "phash", choices=("phash", "ahash", "dhash", "whash")),
        Param("size", "雜湊大小", "int", 8, 4, 32, 4),
    )

    def process(self, inputs):
        import imagehash
        from PIL import Image
        p = self.params
        fn = {"phash": imagehash.phash, "ahash": imagehash.average_hash, "dhash": imagehash.dhash, "whash": imagehash.whash}[p["algo"]]
        ha, hb = (fn(Image.fromarray(_rgb(i)), hash_size=p["size"]) for i in inputs)
        d = int(ha - hb)
        self.info = {"text": T("漢明距離 {0} / {1}", d, p['size'] ** 2)}
        return d
