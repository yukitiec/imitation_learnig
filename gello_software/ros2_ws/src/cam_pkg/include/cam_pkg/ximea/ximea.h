#pragma once

//#include "stdafx.h"
#include "xiApiPlusOcv.hpp"
#pragma comment(lib, "xiapi64.lib")

class Ximea : public xiAPIplusCameraOcv {
public:
	/**
	* @brief Constructor for trigger (master/slave) mode camera usage.
	*
	* @param[in] width Image width
	* @param[in] height Image height
	* @param[in] framerate Frame rate
	* @param[in] serialNumber Camera serial number (If 0, connects to any available camera. For multiple cameras, provide the serial number for each camera to connect ports properly)
	* @param[in] expTime_us Exposure time (microseconds)
	* @param[in] isBinning Whether to enable binning
	* @param[in] isFollower Used to specify if this is slave/master camera when synchronizing cameras
	*/
	Ximea(const unsigned int& width, const unsigned int& height, const unsigned int& framerate, const std::string& serialNumber, const unsigned int& expTime_us, const bool& isBinning, const bool& isFollower);
	
	/**
	* @brief Constructor with exposure time specification.
	*
	* @param[in] width Image width
	* @param[in] height Image height
	* @param[in] framerate Frame rate
	* @param[in] serialNumber Camera serial number (If 0, connects to any available camera. For multiple cameras, provide the serial number for each camera to connect ports properly)
	* @param[in] expTime_us Exposure time (microseconds)
	* @param[in] isBinning Whether to enable binning
	* @param[in] capMode Image acquisition mode (0: monochrome, 1: color)
	*/
	Ximea(const unsigned int& width, const unsigned int& height, const unsigned int& framerate, const std::string& serialNumber, const unsigned int& expTime_us, const bool& isBinning, int capMode);
	
	/**
	* @brief Constructor that calculates the exposure time from framerate.
	*
	* @param[in] width Image width
	* @param[in] height Image height
	* @param[in] framerate Frame rate
	* @param[in] serialNumber Camera serial number (If 0, connects to any available camera. For multiple cameras, provide the serial number for each camera to connect ports properly)
	* @param[in] isBinning Whether to enable binning
	*/
	Ximea(const unsigned int& width, const unsigned int& height, const unsigned int& framerate, const std::string& serialNumber, const bool& isBinning);

	/**
	* @brief Check if current acquisition mode is monochrome.
	*
	* @return true if monochrome, false if color
	*/
	bool isCapMono() const
	{
		return isCapMono_;
	}

private:
	const int capMode_; //! Image acquisition mode (0: monochrome, 1: color)
	bool isCapMono_;	//! True if currently set to monochrome acquisition

	/**
	* @brief Initialize the camera (sets device connection, image size, binning, frame rate, exposure time).
	*
	* @param[in] width Image width
	* @param[in] height Image height
	* @param[in] framerate Frame rate
	* @param[in] serialNumber Camera serial number
	* @param[in] expTime_us Exposure time (microseconds)
	* @param[in] isBinning Whether to enable binning
	*/
	int initCamera(const unsigned int& width, const unsigned int& height, const unsigned int& framerate, const std::string& serialNumber, const unsigned int& expTime_us, const bool& isBinning);

	/**
	* @brief If the value exceeds the allowed range, adjust appropriately to the nearest valid step size.
	*
	* @param[in] size Value to be checked/adjusted
	* @param[in] maxSize Maximum allowed value
	* @param[in] step Step size for adjustment
	* @return The adjusted value
	*/
	int limitSizeStep(const unsigned int& size, const unsigned int& maxSize, const unsigned int& step);
};