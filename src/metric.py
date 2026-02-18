"""
Metric evaluation
"""

def area(box):
    """
    Get the absolute area of a box
    
    :param box: Dictionnary with attributes 'class' 'x_ctr' 'y_ctr' 'width' 'height'
    """
    w = box['width']
    h = box['height']
    return w*h


def inter(box1,box2):
    """
    Compute the intersection of area between 2 boxes
    
    :param box1: Dictionnary with attributes 'class' 'x_ctr' 'y_ctr' 'width' 'height'
    :param box2: Same format as box1
    """
    x1 = box1['x_ctr'] ; y1 = box1['y_ctr'] ; w1 = box1['width'] ; h1 = box1['height']
    x2 = box2['x_ctr'] ; y2 = box2['y_ctr'] ; w2 = box2['width'] ; h2 = box2['height']

    interw = max(0, w1/2 + w2/2 - abs(x1-x2))
    interh = max(0, h1/2 + h2/2 - abs(y1-y2))

    return interw * interh


def union(box1,box2):
    """
    Compute the union of the areas of 2 boxes
    
    :param box1: Dictionnary with attributes 'class' 'x_ctr' 'y_ctr' 'width' 'height'
    :param box2: Same format as box1
    """
    return area(box1) + area(box2) - inter(box1,box2)


def eval(predLabels, trueLabels):
    """
    Compute mean IoU for a prediction set
    Can be use for a single image too by encapsulating the labels in a list
    
    :param predLabels: (list of n lists of dictionnaries) Predicted labels (each frame correspond to a list of detections, can be empty)
    :param trueLabels: (list of n lists of dictionnaries) Ground Truth labels
    """
    n = len(trueLabels)
    assert n == len(predLabels) and n != 0
    mean_score = 0

    for filename in trueLabels.keys():

        trueBoxes = trueLabels[filename]
        predBoxes = predLabels[filename]

        # Special cases handling
        if not trueBoxes and not predBoxes:
            mean_score += 1
            continue

        if not trueBoxes or not predBoxes:
            mean_score += 0
            continue

        remaining = predBoxes.copy()
        total_iou = 0

        for gt in trueBoxes:

            best_iou = 0
            best_idx = -1

            for i, pred in enumerate(remaining):
                if pred['class'] == gt['class']:
                    iou = inter(pred, gt) / union(pred, gt)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = i

            if best_idx != -1:
                total_iou += best_iou
                remaining.pop(best_idx)  # Ensure that a prediction is not used several time
            else:
                total_iou += 0  # No match

        frame_score = total_iou / max(len(trueBoxes), len(predBoxes))
        mean_score += frame_score

    return mean_score / n
