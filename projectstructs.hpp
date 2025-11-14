#pragma once
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>

// Structure for a matched pair of features across stereo frames
struct Feature
{
    int cone_index;
    double x_1, y_1; // Coordinates in left frame
    double x_2, y_2; // Coordinates in right frame
};

// Structure for an unmatched feature in a single frame
struct PseudoFeature{
    int cone_index;
    double x, y;
    cv::Mat descriptor;
    int keypoint_index; 
};

// NEW: Structure to group matched features by their originating cone (bounding box

// --- Function Declarations ---

