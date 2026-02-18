"""
Features extraction functions : allows for cleaner pipeline by hiding the machinery here
"""

import skimage as sk
import numpy as np
import cv2
from sklearn.cluster import MiniBatchKMeans
import skimage.morphology as mpy


def extract_box(img,box,margin=0):
    """
    Extract given box from parent image
    
    :param img: W*H*color_channel numpy array
    :param box: Dictionnary with attributes 'class' 'x_ctr' 'y_ctr' 'width' 'height'
    :param margin: Int to add to the box recovered bondaries (in all direction) before extracting
    """
    H,W = img.shape[:2]
    x = box['x_ctr']*W ; y = box['y_ctr']*H
    w = box['width']*W ; h = box['height']*H

    x_top = int(x - w/2) ; x_bot = int(x + w/2)
    y_top = int(y - h/2) ; y_bot = int(y + h/2)

    return img[y_top - margin : y_bot + margin + 1 , x_top - margin : x_bot + margin + 1 , :]

def canny_edge(frame,**parameters):
    """
    Apply Canny edge detector
    
    :param frame: w*h numpy array frame
    :param parameters: canny edge detector parameters
    """
    sigma = 1
    for k,param in parameters.items():
        if k == 'sigma':
            sigma = param

    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    thresh = sk.filters.threshold_otsu(gray)
    mask = gray >= thresh
    return sk.feature.canny(mask,sigma)


def IoU(box1, box2):
    """
    Compute IoU of two boxes
    A bit redundant with the eval.py
    
    :param box1: First box (dictionnary)
    :param box2: Second box
    """
    x1 = box1["x_ctr"] ; y1 = box1["y_ctr"] ; w1 = box1["width"] ; h1 = box1["height"]
    x2 = box2["x_ctr"] ; y2 = box2["y_ctr"] ; w2 = box2["width"] ; h2 = box2["height"]

    box1_xtop = x1 - w1 / 2 ; box1_xbot = x1 + w1 / 2
    box1_ytop = y1 - h1 / 2 ; box1_ybot = y1 + h1 / 2

    box2_xtop = x2 - w2 / 2 ; box2_xbot = x2 + w2 / 2
    box2_ytop = y2 - h2 / 2 ; box2_ybot = y2 + h2 / 2

    inter_xtop = max(box1_xtop, box2_xtop) ; inter_ytop = max(box1_ytop, box2_ytop)
    inter_xbot = min(box1_xbot, box2_xbot) ; inter_ybot = min(box1_ybot, box2_ybot)

    inter_w = max(0, inter_xbot - inter_xtop)
    inter_h = max(0, inter_ybot - inter_ytop)

    inter_area = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2

    union = area1 + area2 - inter_area

    if union <= 0:
        return 0.0

    return inter_area / union


def nms(boxes, scores, iou_threshold=0.3):
    """
    Non-maximum suppression of boxes, accounting for overlap
    
    :param boxes: List of boxes dictionnaries
    :param scores: score array of same length
    :param iou_threshold: Maximum IoU allowed for two overlapping boxes
    """
    idx = list(np.argsort(scores).flatten())
    keep = []

    while len(idx) > 0:
        current = idx[0]
        keep.append(current)

        remaining = []
        for idx in idx[1:]:
            iou = IoU(boxes[current], boxes[idx])
            if iou < iou_threshold:
                remaining.append(idx)

        idx = remaining

    return keep


def get_boxes(test_img,maxboxes=10):
    """
    Object boxes proposition, using two different techniques :
    EdgeBox and Selective Search
    
    :param test_img: Image (as np.array) on which to find candidate boxes
    :param maxboxes: Maximum number of boxes allowed
    """

    ## EdgeBox
    gray = cv2.cvtColor(test_img,cv2.COLOR_RGB2GRAY)
    thresh = sk.filters.threshold_otsu(gray)
    filtered = (gray < thresh).astype(np.float32)

    sed = cv2.ximgproc.createStructuredEdgeDetection("model.yml.gz")
    filtered_rgb = cv2.cvtColor(filtered,cv2.COLOR_GRAY2RGB)
    edges = sed.detectEdges(filtered_rgb)

    orimap = sed.computeOrientation(edges)
    edges = sed.edgesNms(edges, orimap)

    edge_boxes = cv2.ximgproc.createEdgeBoxes()
    edge_boxes.setMaxBoxes(maxboxes)
    boxes, scores = edge_boxes.getBoundingBoxes(edges, orimap)


    ## Selective Search
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(filtered_rgb)
    ss.switchToSelectiveSearchFast()

    rects = ss.process()
    rects = rects[:maxboxes]

    H,W = gray.shape
    boxes_eg = [] ; boxes_ss = []
    for (x,y,w,h) in boxes:
        boxes_eg.append({'x_ctr' : (x + w/2)/W,'y_ctr' : (y + h/2)/H,'width' : w/W,'height' : h/H})
    for (x,y,w,h) in rects:
        boxes_ss.append({'x_ctr' : (x + w/2)/W,'y_ctr' : (y + h/2)/H,'width' : w/W,'height' : h/H})

    keep_indices = nms(boxes_eg, scores, iou_threshold=0.4)
    boxes_eg = [boxes_eg[i] for i in keep_indices]
    boxes_eg = boxes_eg[:min(len(boxes_eg),maxboxes)]


    return boxes_eg,boxes_ss

def get_boxes2(test_img,maxboxes=10,area_thresh=1e-2):
    """
    Object boxes proposition, using HSV thresholding,
    morphological opening and connected component 
    detection
    
    :param test_img: Image (as np.array) on which to find candidate boxes
    :param maxboxes: Maximum number of boxes allowed
    :param area_tresh: Minimum area of a component to be picked up by a box
    """
    hsv = cv2.cvtColor(test_img,cv2.COLOR_RGB2HSV)

    # Blue filter
    lower_blue = np.array([100, 150, 0])
    upper_blue = np.array([140, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Green filter
    lower_green = np.array([35, 150, 0])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Red filter : as red wrap in the HSV domain, there is 2 masks
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2

    open = mpy.opening(blue_mask + green_mask + red_mask)
    nb_labels,_,stats,__ = cv2.connectedComponentsWithStats(open, 8, cv2.CV_32S)

    boxes = [] ; H,W = test_img.shape[:2] ; areas = []

    for i in range(1, nb_labels):  # 0 label stands for bckg
        x = stats[i, cv2.CC_STAT_LEFT]/W
        y = stats[i, cv2.CC_STAT_TOP]/H
        w = stats[i, cv2.CC_STAT_WIDTH]/W
        h = stats[i, cv2.CC_STAT_HEIGHT]/H
        area = stats[i, cv2.CC_STAT_AREA]/(W*H)

        if area > area_thresh: # Area thresholding
            areas.append(area)
            boxes.append({'x_ctr':x+w/2,'y_ctr':y+h/2,'width':w,'height':h})

    if len(boxes) == 0:
        return []
    else:
        sort_idx = list(np.argsort(area).flatten())
        keep = [boxes[i] for i in sort_idx]
        return keep[:max(len(keep),maxboxes)]



def create_vocab(imgs_train,labels_train,sift,vocab_size=200):
    """
    Create a Bag of SIFT vocabulary in the form of a 
    k-means model which number of cluster corresponds
    to the number of words in the vocabulary
    
    :param imgs_train: Train images (dictionnary)
    :param labels_train: Train labels (dictionnary)
    :param sift: SIFT model to use
    :param vocab_size: Desired size of the vocabulary
    """
    all_descriptors = []

    for (filename,img) in imgs_train.items():

        boxes = labels_train[filename]

        for box in boxes:
            frame = extract_box(img,box)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kp, des = sift.detectAndCompute(gray, None)

            if des is not None:
                all_descriptors.append(des)

    all_descriptors = np.vstack(all_descriptors)

    vocab = MiniBatchKMeans(n_clusters=vocab_size, batch_size=10000)
    vocab.fit(all_descriptors)

    return vocab

def get_train_features(imgs_train,labels_train,sift,vocab):
    """
    Computes train features as occurence of vocabulary words
    for each training box and corresponding class label
    
    :param imgs_train: Train images (dictionnary)
    :param labels_train: Train labels (dictionnary)
    :param sift: SIFT model to use
    :param vocab: K-means model representing vocabulary
    """
    X_train = []
    y_train = []

    for (filename,img) in imgs_train.items():

        boxes = labels_train[filename]

        for box in boxes:
            frame = extract_box(img,box)
            hist = compute_histogram(frame,sift,vocab)

            X_train.append(hist)
            y_train.append(box['class'])

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    return X_train,y_train

def compute_histogram(frame,sift,vocab):
    """
    Computes the histogram on the vocabulary
    of an extracted frame
    
    :param frame: extracted frame (numpy array)
    :param sift: SIFT model to use
    :param vocab: K-means model representing vocabulary
    """
    gray = cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
    kp, des = sift.detectAndCompute(gray, None)

    vocab_size = vocab.cluster_centers_.shape[0]
    hist = np.zeros(vocab_size)

    if des is not None:
        words = vocab.predict(des)
        for w in words:
            hist[w] += 1

    hist = hist / (np.linalg.norm(hist) + 1e-6)
    return hist

def classify_boxes(boxes,img,clf,sift,vocab,empty_tresh=0.4):
    """
    Classifies a list of candidate boxes and generates corresponding
    predicted label
    
    :param boxes: List of boxes (dictionnaries)
    :param img: Image from which boxes where extracted (numpy array)
    :param clf: Classifier model
    :param sift: SIFT model to use
    :param vocab: K-means model representing vocabulary
    :param empty_tresh: Threshold to label a box as empty (no object)
    """
    detections = []
    for box in boxes:
        frame = extract_box(img,box)
        hist = compute_histogram(frame,sift,vocab)
        proba = clf.predict_proba([hist])

        class_id = np.argmax(proba)
        score = np.max(proba)

        detections.append({"box":box,"score":score,"class":class_id})

    detections = [d for d in detections if d["score"] > empty_tresh]

    if len(detections) != 0:

        final_detections = []

        for c in np.unique([d["class"] for d in detections]):

            class_boxes = []
            class_scores = []

            for d in detections:
                if d["class"] == c:
                    class_boxes.append(d["box"])
                    class_scores.append(d["score"])
                    
            keep = nms(class_boxes,class_scores)

            for d in [detections[i] for i in keep]:
                box = d['box']
                box["class"] = d["class"]
                final_detections.append(box)

        detections = final_detections

    return detections