/**
* @brief Display Image information.
*/

#pragma once

#include "cam_pkg/common_include.h"

/**
* @struct DispInfo
* @brief Display information struct
*/
struct DispInfo {
private:
	spsc_queue<dispData_t> &queDispInfo_; //!< Display data lock-free queue
	const unsigned int height_; //!< Display image height
	const unsigned int width_;  //!< Display image width
	cv::Point2d clkPos_;        //!< Mouse click position
	cv::Point2d lastClkPos_;    //!< Last obtained click position (updated in getClkPos)
	bool isTerminate_;          //!< Termination flag
	std::array<int, 2> threshs_; //!< Threshold values (slider minimum and maximum)
	const bool imgMono_;        //!< Image color (true: monochrome, false: color)

	/**
	* @brief Terminate display
	*
	* @retval 0 Terminated
	*/
	int terminateDisplay() {
		isTerminate_ = true;
		return 0;
	}

public:
	/**
	* @brief Constructor
	* @param[in] queDispInfo Display data queue
	* @param[in] width Image width
	* @param[in] height Image height
	* @param[in] imgMono Set true for monochrome image, false for color
	*/
	DispInfo(decltype(queDispInfo_) &queDispInfo, const unsigned int width, const unsigned int height, bool imgColor);

	/**
	* @brief Display image, get mouse click position and display intensity
	*
	* @param[out] isSaveImage Flag for image saving (set when 's' is pressed)
	*
	* @note 
	* - "q": terminate program
	* - "s": start image save (for debug)
	* - "S": stop image save
	*/
	int operator()(std::atomic<bool> &isSaveImage);

	/**
	* @brief Get the latest click position
	* 
	* @param [out] pos Latest mouse click position
	*
	* @retval 0 Success
	* @retval 1 No update from the previous value 
	*/
	int getClkPos(cv::Point2d &pos);

	/**
	* @brief Check termination flag
	*
	* @retval true Terminated
	* @retval false Not terminated
	*/
	bool isTerminate() {
		return isTerminate_;
	}

	/**
	* @brief Get the slider-set threshold value
	*
	* @param [in] camIndex Camera index
	*
	* @return Threshold value
	*/
	int getBinThresh(int camIndex) const;
};