/**
* @brief Type definitions for image and data structures used in the Ximea interface.
*/
#pragma once

// Stereo image (pair of grayscale images)
using stereoImage = std::array<cv::Mat1b, 2>; ///< Stereo Image
using saveImages_t = std::vector<stereoImage>; ///< Array of images for saving
constexpr unsigned int maxSaveImageNum = 2000; ///< Maximum number of images to save

/// @brief Display data structure
struct dispData_t {
    unsigned long frameCount;
    std::array<cv::Mat1b, 2> srcs;
};

constexpr std::size_t capacity = 3; ///< Capacity for spsc_queue
template <typename T>
using spsc_queue = boost::lockfree::spsc_queue<T, boost::lockfree::capacity<capacity>>; ///< Single-producer, single-consumer lock-free queue

// Data for communication
using sendData_t = std::array<double, 10>; ///< Data array to send
using recvData_t = std::array<double, 5>;  ///< Data array to receive