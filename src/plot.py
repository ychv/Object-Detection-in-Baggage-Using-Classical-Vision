"""
Plot utils functions
"""

import cv2

def show_boxes(img,boxes,color='g'):
    """
    Highlight boxes on an image
    
    :param img: W*H*color_channel numpy array image
    :param boxes: list of boxes dictionnaries to plot on the image
    :param color: color of the highlighting ('g' or 'r' for green or red)
    """
    H,W = img.shape[:2]
    new_img = img.copy()
    for box in boxes:
        x = box['x_ctr']*W ; y = box['y_ctr']*H
        w = box['width']*W ; h = box['height']*H

        x_top = int(x - w/2) ; x_bot = int(x + w/2)
        y_top = int(y - h/2) ; y_bot = int(y + h/2)

        if color == 'g':
            color_val = [0,255,0]
        elif color == 'r':
            color_val = [255,0,0]
        else:
            raise("Invalid color : use 'g' or 'r'")

        cv2.rectangle(new_img,(x_top,y_top),(x_bot,y_bot),color_val,2)

    return new_img