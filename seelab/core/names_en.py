"""English names of nodes and categories.

Purpose: people who prefer English can search in natural English (for example "edge", "blur", "face mesh", "people counter"),
not only by OpenCV function names; the UI can also show English names only (View > Node name display).
When adding a node, add a line to NAMES_EN (the key is the node TYPE); a node without an entry falls back to its type id for the English name and a test reminds you.
"""

NAMES_EN = {
    "collector": "Sample collector", "trained_target": "Custom target detector (trained model)",
    "rgbfilter": "RGB color filter", "hslfilter": "HSL color filter", "labfilter": "CIELAB color filter",
    "oklchfilter": "OKLCH color filter", "cmykfilter": "CMYK color filter", "colordist": "Color distance filter (target color, delta E)",
    "absdiff": "Difference (absdiff)", "adaptive": "Adaptive threshold", "applymask": "Apply mask",
    "aruco": "ArUco / AprilTag markers", "barcode": "Barcode detector (OpenCV)", "bgsub": "Background subtraction",
    "bilateral": "Bilateral filter", "blend": "Blend / overlay (addWeighted)", "blob": "Blob detector",
    "blur": "Blur / smoothing", "brightness": "Brightness / contrast / gamma", "camera": "Camera source",
    "canny": "Canny edge detector", "clahe": "CLAHE contrast enhancement", "components": "Connected components",
    "contours": "Contour detection", "count": "Count", "crop": "Crop (ROI)", "cropbox": "Crop by boxes",
    "cvtcolor": "Color space conversion", "distance": "Distance transform", "drawboxes": "Draw boxes",
    "drawcontours": "Draw contours", "drawlines": "Draw lines", "drawpoints": "Draw points",
    "equalize": "Histogram equalization", "featurematch": "Feature matching (object recognition)",
    "felzenszwalb": "Felzenszwalb segmentation", "fft": "Frequency spectrum (FFT)",
    "file": "File source (image / video)", "filter2d": "Custom convolution kernel",
    "filterboxes": "Filter boxes (score / NMS)", "folder": "Image folder source", "framediff": "Frame difference",
    "frangi": "Frangi ridge filter", "haar": "Haar cascade detector", "hf_clip": "Zero-shot classification (CLIP)",
    "hf_depth": "Depth estimation (Depth Anything V2)", "hf_detect": "Object detection (DETR)",
    "hf_owl": "Open-vocabulary detection (OWL-ViT)", "hf_segment": "Semantic segmentation (SegFormer)",
    "histogram": "Histogram plot", "hog": "HOG people detector", "hogviz": "HOG gradient visualization",
    "houghcircles": "Hough circle detector", "houghlines": "Hough line detector", "hsv": "HSV color filter",
    "hull": "Convex hull", "imagehash": "Perceptual image hash", "inrange": "Color range (any color space)",
    "invert": "Invert", "keypoints": "Keypoint detector (ORB / AKAZE / SIFT)", "kmeans": "K-means color quantization",
    "laplacian": "Laplacian", "lbp": "LBP texture", "linecross": "Line crossing counter",
    "lsd": "Line segment detector (LSD)", "maskop": "Mask operations (AND / OR / XOR)", "meanshift": "Mean-shift filter",
    "minrect": "Minimum area rectangle", "morph": "Morphology (erode / dilate)",
    "mp_classify": "MediaPipe image classification", "mp_facedetect": "MediaPipe face detection",
    "mp_facemesh": "MediaPipe face mesh", "mp_gesture": "MediaPipe gesture recognition",
    "mp_hands": "MediaPipe hand landmarks", "mp_object": "MediaPipe object detection",
    "mp_pose": "MediaPipe pose estimation", "mp_segment": "MediaPipe image segmentation",
    "mser": "MSER stable regions", "nlmeans": "Non-local means denoising", "normalize": "Normalize (stretch to 0-255)",
    "ocr": "Text recognition (RapidOCR)", "opticalflow": "Optical flow", "perspective": "Perspective correction",
    "qr": "QR code detector", "quality": "Image quality metrics", "recorder": "Save images / record video",
    "resize": "Resize", "rotate": "Rotate / flip", "runningavg": "Temporal average",
    "sam": "Segment Anything (SAM / SAM 2 / FastSAM)", "screen": "Screen capture", "shapes": "Shape classifier",
    "sharpen": "Sharpen (unsharp mask)", "similarity": "Image similarity", "skeleton": "Skeleton / thinning",
    "slic": "SLIC superpixels", "sobel": "Sobel / Scharr gradient", "split": "Split channels",
    "stack": "Stack images side by side", "template": "Template matching", "text": "Draw text",
    "threshold": "Threshold", "trackboxes": "Multi-object tracking (ByteTrack / SORT)",
    "tracker": "Single-object tracker", "watershed": "Watershed segmentation", "whitebalance": "White balance",
    "yolo": "YOLO (Ultralytics)", "yoloonnx": "YOLO ONNX (OpenCV DNN)", "yoloworld": "YOLO-World open-vocabulary",
    "yunet": "YuNet face detector", "zonecount": "Zone counter", "zxing": "ZXing barcode reader",
}

CATEGORIES_EN = {
    "來源": "Source", "色彩": "Color", "濾波": "Filter", "形態學": "Morphology", "門檻": "Threshold", "邊緣": "Edge",
    "幾何": "Geometry", "輪廓與形狀": "Contours and shapes", "特徵": "Features", "偵測": "Detection",
    "運動": "Motion", "深度學習": "Deep learning", "運算": "Compute and combine", "繪製與輸出": "Draw and output",
    "自訂模組": "Custom modules", "其他": "Other",
}
