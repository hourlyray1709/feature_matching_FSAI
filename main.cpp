#include <opencv2/opencv.hpp>
#include <limits> 
#include <opencv2/features2d.hpp>  // For SIFT and other feature detectors
#include "projectstructs.hpp"      // to simulate workflow in actual codebase 

// TUNING: Epipolar search margin (pixels up/down to look in right image)
static const int kEpipolarMargin = 2;

bool is_safe_roi(const cv::Mat& frame, cv::Rect roi) {
    return (roi.x >= 0 && roi.y >= 0 && 
            roi.x + roi.width <= frame.cols && 
            roi.y + roi.height <= frame.rows &&
            roi.width > 0 && roi.height > 0);
}

float L2_score(cv::Mat descriptor_1, cv::Mat descriptor_2){
    float dist = cv::norm(descriptor_1, descriptor_2, cv::NORM_L2);
    return dist;
}

int main(){
    int step = 20; 

    // task 1 - read an image, assume 100x100 
    cv::Mat image_one = cv::imread("../first_image.webp");           // expects these images to be in same dir as main.cpp, and expects to be built in a build dir 
    cv::Mat image_two = cv::imread("../second_image.webp");
    
    // task 2 - extract features from simulated bounding boxes 
    std::vector<cv::KeyPoint> debug_left_keypoints; 
    std::vector<cv::KeyPoint> debug_right_keypoints; 
    
    cv::Ptr<cv::SIFT> sift_detector = cv::SIFT::create(); 
    
    std::vector<PseudoFeature> left_features; 
    std::vector<PseudoFeature> right_features; 
    
    for (int i = 0; i < image_one.cols; i+=step){          // replace this with looping over bounding boxes in actual code base 
    	for (int j = 0; j < image_one.rows; j+=step){
    	    int sim_box_index = i + j; 
	    cv::Rect box_rect(i,j,step,step);              // simulate bounding boxes 
	    cv::Mat box_roi;
	    box_roi = image_one(box_rect);
	    std::vector<cv::KeyPoint> left_keypoints; 
	    cv::Mat left_descriptors; 
	    
	    sift_detector->detectAndCompute(box_roi, cv::noArray(), left_keypoints, left_descriptors);   // get features from the roi 
	    
	    for (int k = 0; k < left_keypoints.size(); ++k){
	    	left_keypoints[k].pt.x += i;                 // simulate fixing relativity to box 
	    	left_keypoints[k].pt.y += j; 
	    	
	    	debug_left_keypoints.push_back(left_keypoints[k]);  // to show positions of keypoints later 
	    	
	    	PseudoFeature left_feature; 
	    	left_feature.cone_index = sim_box_index;
	    	left_feature.x = left_keypoints[k].pt.x;
	    	left_feature.y = left_keypoints[k].pt.y;
	    	left_feature.descriptor = left_descriptors.row(k);  
	    	left_feature.keypoint_index = debug_left_keypoints.size() - 1;
	    	left_features.push_back(left_feature);           // put them all in left_features 	
	    }        	
    	}
    }
    
    // extract features from simulated right frame 
    std::vector<cv::KeyPoint> right_keypoints; 
    cv::Mat right_descriptors; 
    sift_detector->detectAndCompute(image_two, cv::noArray(), right_keypoints, right_descriptors); 
    
    std::unordered_map<int, std::vector<PseudoFeature>> y_map; 
    
    for (int i = 0; i < right_keypoints.size(); ++i){
    
        PseudoFeature right_feature; 
        right_feature.x = right_keypoints[i].pt.x;
        right_feature.y = right_keypoints[i].pt.y;
        right_feature.descriptor = right_descriptors.row(i);
        right_feature.cone_index = 0; 
        right_feature.keypoint_index = debug_right_keypoints.size(); 
        right_features.push_back(right_feature);
        
        y_map[right_feature.y].push_back(right_feature);
        
        debug_right_keypoints.push_back(right_keypoints[i]);
    }
    
    cv::Mat debug_left_keypoints_image; 
    cv::Mat debug_right_keypoints_image;
    
    // DEBUG CODE TO SHOW KEYPOINTS 
    //cv::drawKeypoints(image_one, debug_left_keypoints, debug_left_keypoints_image);
    //cv::drawKeypoints(image_two, debug_right_keypoints, debug_right_keypoints_image); 
    
    //cv::namedWindow("windowOne", cv::WINDOW_NORMAL);
    //cv::namedWindow("windowTwo", cv::WINDOW_NORMAL);
    
    //cv::imshow("windowOne", debug_left_keypoints_image); 
    //cv::imshow("windowTwo", debug_right_keypoints_image); 
    
    
    // task 3 - feature matching by comparing descriptor matrix
    std::vector<cv::DMatch> matches; 
    for (int i = 0; i < left_features.size(); i++){
        cv::DMatch match;
    	PseudoFeature left_feature_i = left_features[i];
    	int y = left_feature_i.y; 
    	cv::Mat left_descriptor = left_feature_i.descriptor; 
    	float minScore = std::numeric_limits<float>::max();   // make really big min score to allow saving of better matches 
    	PseudoFeature best_match; 
    	
    	for (int j = y - kEpipolarMargin; j < y + kEpipolarMargin; ++j){
    	    
    	    bool key_exists = y_map.find(j) != y_map.end();
    	    if (key_exists){
    	        std::vector<PseudoFeature> possible_matches = y_map[j];
    	        
    	        for (int k = 0; k < possible_matches.size(); ++k){
    	            PseudoFeature possible_match = possible_matches[k];
    	            float score = L2_score(left_descriptor, possible_match.descriptor); 
    	            if (score < minScore){
    	                minScore = score; 
    	                best_match = possible_match; 
    	            }        
    	        }        
    	    }
    	    else{
    	        continue;
    	    }
    	}
    	
    	// DEBUG:: to show matching results 
    	match.queryIdx = left_feature_i.keypoint_index;
    	match.trainIdx = best_match.keypoint_index; 
    	match.distance = minScore; 
    	matches.push_back(match);
    }
    
    
    // DEBUG:: for testing matching 
    cv::Mat output;
    cv::drawMatches(image_one, debug_left_keypoints, image_two, debug_right_keypoints, matches, output); 
    cv::namedWindow("windowOne", cv::WINDOW_NORMAL);
    cv::imshow("windowOne", output);
    
    
    
    
    
    
    
    cv::waitKey(0);
    return 0;
}
