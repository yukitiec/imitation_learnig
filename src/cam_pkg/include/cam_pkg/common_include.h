#pragma once

//#include <torch/torch.h>
//#include <torch/script.h>
//#include <c10/cuda/CUDACachingAllocator.h> //for releasing GPU cache.

//utility
#include <iostream>
#include <string>
#include <chrono>
#include <atomic>
#include <thread>
#include <vector>
#include <array>
#include <queue>
#include <mutex>
#include <chrono>
#include <fstream>
#include <sstream> // For stringstream
#include <ctime>
//#include <direct.h> //WIndows - specific
#include <sys/stat.h>
#include <cmath>
#include <filesystem>
#include <iomanip>

//Matrix
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Core>

//boost : about queue
#include <boost/asio.hpp>
#include <boost/lockfree/spsc_queue.hpp>

//opencv
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
//#include <opencv2/optflow.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
//#include <opencv2/optflow/rlofflow.hpp>
//#include <opencv2/tracking.hpp>
#include "opencv2/core.hpp"
#include <opencv2/core/utility.hpp>
#include "opencv2/core/hal/hal.hpp"
#include "opencv2/core/ocl.hpp"
//#include <opencv2/tracking/tracking_legacy.hpp>

#include "cam_pkg/ximea/ximea.h"

//existed header files
#include "cam_pkg/ximea/type_definition.h"
#include "cam_pkg/ximea/display_info.h"
#include <iso646.h> 

#define SYNC_CAMERAS (1) // 1: Synchronize cameras, 0: Do not synchronize