# Object Detection in Baggage Using Classical Vision

## Data
Data can be found at https://www.kaggle.com/competitions/vic-vision-par-ordinateur-object-detection-in-baggage-using-classic/data

## Description
Object detection is a standard task in computer vision. Here we will focus on detecting several classes of
dangerous objects (hammers, knives, guns, wrenches, handcuffs and bullets) in x-ray scan of luggage. The task
is two-fold : we need to generate object proposal boxes, and then classify the detected box.

### Pipeline

Training:
- Gaussian SVC on Bag of SIFT features, obtains by k-means with 200 words (cluster centers)
- Trains on GT boxes

Predicting:
- Object boxes proposal using EdgeBox, Selective Search or a custom pipeline using HSV thresholding, opening and connected components detection
- Get histogram of words for each box and use it to predict class

### Organisation
The repository is organised as followed
```
/-- results                     # Interesting plots
/-- saved_predictions           # Precomputated predictions
/-- src
    +-- data_IO.py              # Utility functions for data import and export
    +-- features_extraction.py  # Utility functions for features extraction and prediction
    +-- metric.py               # Evaluation function and helper functions
    +-- plot.py                 # Plot utility functions
/-- xray_data                   # Actual data
+-- model.yml.gz                # Model used for EdgeBox
+-- notebook.ipynb              # Logbook that can be used to reproduce the results in the report
+-- Report.pdf                  # Short report
+-- requirements.txt            # Requirements 
```

## Notebook
The notebook can be used to train the classifers, make predictions, and is organized as a logbook following the thought process of this project. Little tests are purposely kept for the reader.
Note that huge improvements can be made on this project.