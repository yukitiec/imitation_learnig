#include "cam_pkg/ximea/display_info.h"

// Retrieve mouse position callback
static void on_mouse(int event, int x, int y, int flags, void *param)
{
	cv::Point2d *pos = static_cast<cv::Point2d *>(param);
	if (event == cv::EVENT_LBUTTONDOWN) {
		pos->x = x;
		pos->y = y;
	}
}

// DispInfo
/**
* @brief Constructor
* @param[in] queDispInfo Display data queue
* @param[in] width Image width
* @param[in] height Image height
* @param[in] imgMono Set true for monochrome image, false for color
*/
DispInfo::DispInfo(decltype(queDispInfo_) &queDispInfo, const unsigned int width, const unsigned int height, bool imgMono /*= true*/)
	: queDispInfo_(queDispInfo)
	, width_(width)
	, height_(height)
	, clkPos_(-1.0, -1.0)
	, lastClkPos_(-1.0, -1.0)
	, isTerminate_(false)
	, threshs_{30, 30}
	, imgMono_(imgMono)
{}

/**
* @brief Display image, get mouse click position and display intensity
*
* @param[out] isSaveImage Flag for image saving (set when 's' is pressed)
*
* @note When the image window has focus, the following keys have meaning:
* - "q": terminate program
* - "s": start image save (for debug)
* - "S": stop image save
*/
int DispInfo::operator()(std::atomic<bool>& isSaveImage)
{
	const std::string winName = "image";
	cv::namedWindow(winName);
	// Mouse callback for retrieving click position
	//cv::setMouseCallback(winName, on_mouse, (void *)&clkPos_); // Uncomment to enable mouse click capture

	dispData_t dispData;
	std::array <cv::Mat3b, 2> rgbSrcs;
	cv::Mat3b disp;
	unsigned long frameCount = 0, prevFrameCount = 0;
	cv::Scalar markColor[5] = { {51, 0, 230}, {225, 169, 44}, {118, 202, 147}, {0, 200, 252}, {124, 13, 154} }; // Example marker colors
	const cv::Point imgCenter(width_ / 2.0, height_ / 2.0);
	const double dispFontSize = 0.8; // Text display size

	using timeT = std::chrono::high_resolution_clock;
	auto startT = timeT::now();

	//cv::VideoWriter writer("video.mp4", cv::VideoWriter::fourcc('X', '2', '6', '4'), 30, cv::Size(2*width_, height_));
	cv::Mat3b outputImage;

	while (cv::getWindowProperty(winName, 0) >= 0) {
		// Get data from the queue
		if (!queDispInfo_.pop(dispData)) {
			std::this_thread::yield();
			continue;
		}

		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::microseconds>(timeT::now() - startT).count() / 1000;
		startT = timeT::now();
		// Display
		frameCount = dispData.frameCount;
		cv::cvtColor(dispData.srcs[0], rgbSrcs[0], cv::COLOR_GRAY2BGR);
		cv::cvtColor(dispData.srcs[1], rgbSrcs[1], cv::COLOR_GRAY2BGR);

		// Possible: Draw on rgbSrcs here

		// Display
		auto fps = (frameCount - prevFrameCount) * 1000.0 / elapsed_ms;
		cv::setWindowTitle(winName, std::to_string(fps) + " fps");

		cv::hconcat(rgbSrcs[0], rgbSrcs[1], disp);
		//cv::hconcat(dispData.srcs[0], dispData.srcs[1], disp);
		cv::imshow(winName, disp);
		auto key = cv::waitKey(1);
		if (key == 'q') {
			break;
		}
		else if (key == 's') {
			isSaveImage = true;
		}
		else if (key == 'S') {
			isSaveImage = false;
		}
		prevFrameCount = frameCount;
	}
	terminateDisplay();
	return 0;
}

/**
* @brief Get the latest click position
*
* @param [out] pos Latest mouse click position
*
* @retval 0 Success
* @retval 1 No update from the previous value
*/
int DispInfo::getClkPos(cv::Point2d &pos)
{
	pos = clkPos_;
	if (clkPos_ == lastClkPos_) {
		return 1;
	}
	lastClkPos_ = clkPos_;
	return 0;
}

/**
* @brief Get the slider-set threshold value
*
* @param [in] camIndex Camera index
*
* @return Threshold value
*/
int DispInfo::getBinThresh(int camIndex) const
{
	return threshs_[camIndex];
}
