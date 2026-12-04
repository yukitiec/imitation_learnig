#include "cam_pkg/common_include.h"

//#include "ximea.h"
/**
* @brief Ximea constructor for triggerable camera use
*
* @param[in] width      Image width
* @param[in] height     Image height
* @param[in] framerate  Frame rate
* @param[in] serialNumber  Camera serial number (if "0", binds to the first available camera)
* @param[in] expTime_us Exposure time in microseconds
* @param[in] isBinning  Enable binning or not
* @param[in] isFollower Determines whether this is a master or slave for trigger input
*/
Ximea::Ximea(const unsigned int& width, const unsigned int& height, const unsigned int& framerate, const std::string& serialNumber, const unsigned int& expTime_us, const bool& isBinning /*= true*/, const bool& isFollwer /*= false*/)
	:capMode_(0)
{

	initCamera(width, height, framerate, serialNumber, expTime_us, isBinning);

	// Trigger configuration
	if (!isFollwer) {
		// Master (output trigger)
		SetTriggerSource(XI_TRG_OFF);
		SetGPOSelector(XI_GPO_PORT1);
		SetGPOMode(XI_GPO_EXPOSURE_ACTIVE);
	} else {
		// Follower (input trigger)
		SetTriggerSource(XI_TRG_EDGE_RISING);
		SetGPISelector(XI_GPI_PORT1);
		SetGPIMode(XI_GPI_TRIGGER);
	}

	// Start camera
	std::cout << "Starting acquisition..." << std::endl;
	StartAcquisition();
	std::cout << "Camera started!!" << std::endl;
}
/**
* @brief Ximea constructor with explicit exposure time setting
*
* @param[in] width      Image width
* @param[in] height     Image height
* @param[in] framerate  Frame rate
* @param[in] serialNumber Camera serial number (if "0", binds to the first available camera)
* @param[in] expTime_us  Exposure time in microseconds
* @param[in] isBinning   Enable binning or not
* @param[in] capMode     Capture mode (0: mono, 1: color)
*/
Ximea::Ximea(const unsigned int& width, const unsigned int& height, const unsigned int& framerate, const std::string& serialNumber, const unsigned int& expTime_us, const bool& isBinning /*= true*/, int capMode /*= 0*/)
	:capMode_(capMode), isCapMono_(true)
{
	initCamera(width, height, framerate, serialNumber, expTime_us, isBinning);

	// Start camera
	std::cout << "Starting acquisition..." << std::endl;
	StartAcquisition();
	std::cout << "Camera started!!" << std::endl;
}
/**
* @brief Ximea constructor with calculated exposure based on frame rate
*
* @param[in] width      Image width
* @param[in] height     Image height
* @param[in] framerate  Frame rate
* @param[in] serialNumber  Camera serial number (if "0", binds to the first available camera)
* @param[in] isBinning     Enable binning or not
*/
Ximea::Ximea(const unsigned int& width, const unsigned int& height, const unsigned int& framerate, const std::string& serialNumber, const bool& isBinning /*= true*/)
	:capMode_(0)
{
	const int expOffset = 210; // Offset to ensure exposure time is safely below max for the given framerate, prevent overlapping exposures, tune as needed
	const unsigned int expTime_us = static_cast<int>(1000.0 * 1000.0 / framerate) - expOffset;

	initCamera(width, height, framerate, serialNumber, expTime_us, isBinning);

	// Start camera
	std::cout << "Starting acquisition..." << std::endl;
	StartAcquisition();
	std::cout << "Camera started!!" << std::endl;
}

/**
* @brief Camera setup (connection, image size, binning, frame rate, exposure, trigger, etc.)
*
* @param[in] width        Image width
* @param[in] height       Image height
* @param[in] framerate    Frame rate
* @param[in] serialNumber Camera serial number
* @param[in] expTime_us   Exposure time in microseconds
* @param[in] isBinning    Enable binning or not
*/
int Ximea::initCamera(const unsigned int& width, const unsigned int& height, const unsigned int& framerate, const std::string& serialNumber, const unsigned int& expTime_us, const bool& isBinning)
{
	std::cout << "Initialize camera" << std::endl;
	// Open camera
	char serialChar[24];
	std::cout << serialNumber << std::endl;
	if (serialNumber == "0") {
		OpenFirst();
	}
	else {
		OpenBySN(serialNumber.c_str());
	}
	GetSerialNumber(serialChar, sizeof(serialChar) / sizeof(serialChar[0]));
	std::cout << "Opening camera[" << serialChar << "]..." << std::endl;

	if (IsSensorColor() == 1 && capMode_ == 1) {
		SetImageDataFormat(XI_IMG_FORMAT::XI_RGB24);
		isCapMono_ = false;
		std::cout << "Capture color image" << std::endl;
	} else {
		SetImageDataFormat(XI_IMG_FORMAT::XI_MONO8);
		std::cout << "Capture grayscale image" << std::endl;
	}

	SetSensorFeatureSelector(XI_SENSOR_FEATURE_ZEROROT_ENABLE);
	SetSensorFeatureValue(1000);

	// Binning
	// Get max size for binning decisions
	const auto maxWidth = GetWidth_Maximum();
	const auto maxHeight = GetHeight_Maximum();
	if (isBinning && width <= maxWidth * 0.5 && height <= maxHeight * 0.5) {
		SetDownsampling(XI_DWN_2x2);
		SetDownsamplingType(XI_SKIPPING);
	}

	// Image size
	const auto widthStep = GetWidth_Increment();
	const auto heightStep = GetHeight_Increment();
	SetWidth(limitSizeStep(width, maxWidth, widthStep));
	SetHeight(limitSizeStep(height, maxHeight, heightStep));
	std::cout << "Image Width: " << GetWidth() << std::endl;
	std::cout << "Image Height: " << GetHeight() << std::endl;

	// Center offsets (rounded to available - for use with smaller than max image)
	SetOffsetX(GetOffsetX_Maximum() / 2);
	SetOffsetY(GetOffsetY_Maximum() / 2);
	std::cout << "Offset X: " << GetOffsetX() << std::endl;
	std::cout << "Offset Y: " << GetOffsetY() << std::endl;

	// Acquisition timing: framerate driven, adjust exposure as needed
	SetAcquisitionTimingMode(XI_ACQ_TIMING_MODE_FRAME_RATE);
	// Frame rate and exposure configuration:
	SetExposureTime(100);
	auto frameRate = static_cast<float>(framerate);
	// Restrict within camera's spec, apply guard margin
	const auto maxFR = static_cast<float>(GetFrameRate_Maximum() * 0.9f);
	const auto minFR = static_cast<float>(GetFrameRate_Minimum() * 1.1f);
	frameRate = std::min(frameRate, maxFR);
	frameRate = std::max(frameRate, minFR);
	SetFrameRate(frameRate);

	const unsigned int maxExpTime = static_cast<unsigned int>(1000.0 * 1000.0 / frameRate * 0.9); // Max exposure time for current framerate (~90% of period)
	SetExposureTime(std::min(expTime_us, maxExpTime));
	SetFrameRate(frameRate);

	std::cout << "Frame rate: " << GetFrameRate() << std::endl;
	std::cout << "Exp. Time: " << GetExposureTime() << std::endl;

	// Disable auto-exposure/gain for consistent results
	DisableAutoExposureAutoGain();

	return 0;
}
/**
* @brief Ensures image size is a valid value, stepped appropriately and not exceeding maximum
*
* @param[in] size    Target size
* @param[in] maxSize Maximum allowed
* @param[in] step    Step increment supported by hardware
* @return Adjusted size
*/
int Ximea::limitSizeStep(const unsigned int& size, const unsigned int& maxSize, const unsigned int& step)
{
	auto checkedSize = std::min(size, maxSize); // Clamp to max
	// Make sure size is a multiple of step, rounding down if not
	if (checkedSize % step != 0) {
		checkedSize -= (step - size % step);
	}
	return checkedSize;
}
