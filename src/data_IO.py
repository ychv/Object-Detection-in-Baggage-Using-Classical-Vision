"""
Data I/O utility functions (importing data, exporting labels,...)
"""

from skimage.io import imread
import os
import pandas as pd
from pathlib import Path

def get_train():
    """
    Get training images and labels as numpy arrays
    """
    imgpath = 'xray_data/images/train/'
    labelpath = 'xray_data/labels/train/'

    imgs = {}
    for file in os.listdir(imgpath):
        filename,ext = os.path.splitext(file)
        imgs[filename] = imread(imgpath + file)
    
    labels = {}
    for file in os.listdir(labelpath):
        filename,ext = os.path.splitext(file)
        boxes = pd.read_csv(labelpath + file,sep=' ',names = ['class','x_ctr','y_ctr','width','height'])
        labels[filename] = boxes.to_dict(orient='records')


    return imgs,labels

def get_val():
    """
    Get validation images and labels as numpy arrays
    """
    imgpath = 'xray_data/images/val/'
    labelpath = 'xray_data/labels/val/'

    imgs = {}
    for file in os.listdir(imgpath):
        filename,ext = os.path.splitext(file)
        imgs[filename] = imread(imgpath + file)
    
    labels = {}
    for file in os.listdir(labelpath):
        filename,ext = os.path.splitext(file)
        boxes = pd.read_csv(labelpath + file,sep=' ',names = ['class','x_ctr','y_ctr','width','height'])
        labels[filename] = boxes.to_dict(orient='records')

    return imgs,labels

def get_test():
    """
    Get test images as numpy arrays
    """
    imgpath = 'xray_data/images/test/'

    imgs = {}
    for file in os.listdir(imgpath):
        filename,ext = os.path.splitext(file)
        imgs[filename] = imread(imgpath + file)

    return imgs

def export_yolo(pred_labels,path='yolo_dir/'):
    """
    Export predictions to a directory to use the conversion function afterward
    
    :param pred_labels: predictions (dict)
    :param path: text files directory path
    """
    for _,(filename,boxes) in enumerate(pred_labels.items()):
        txt_path = path + filename + ".txt"

        with open(txt_path, "w") as f:
            for box in boxes:
                f.write(f"{box['class']} {box['x_ctr']} {box['y_ctr']} {box['width']} {box['height']}\n")


def yolo_to_submission_csv(yolo_dir, output_csv):
    """
    Convert YOLO format txt files to submission CSV.

    Args:
        yolo_dir: Directory containing YOLO .txt files (one per frame)
        output_csv: Path to output submission.csv
    """
    data = []

    for txt_file in sorted(Path(yolo_dir).glob("*.txt")):
        frame_id = txt_file.stem  # filename without extension
        boxes = []

        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls, cx, cy, w, h = map(float, parts)
                    boxes.append([int(cls), cx, cy, w, h])

        data.append({'frame_id': frame_id, 'bbs': str(boxes)})

    pd.DataFrame(data).to_csv(output_csv, index=False)