#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <deque>
#include <filesystem>
#include "cam_pkg/msg/synchronized_images.hpp"

//Dashoard class : real-time display
class D : public rclcpp::Node{
public:

D():Node("display_node"){
	out_=declare_parameter<std::string>(
		"dashboard_video","/gello/datasets/episode_000000/dashboard.mp4");
	fps_=declare_parameter<int>("dashboard_fps",20);
	hist_=declare_parameter<int>("history_samples",300);
	auto q=rclcpp::SensorDataQoS().keep_last(300);
	
	//subscriber
	p_=create_subscription<cam_pkg::msg::SynchronizedImages>(
		"/camera/synchronized_images",rclcpp::QoS(30).reliable(),
		[this](auto m){draw(m);}
	);
	g_=create_subscription<std_msgs::msg::Float64MultiArray>(
		"/q_gello",q,[this](auto m){gv_=m->data;}
	);
	r_=create_subscription<sensor_msgs::msg::JointState>("/q_robot",
		q,[this](auto m){rv_=m->position;}
	);
	f_=create_subscription<std_msgs::msg::Float64MultiArray>("/ur_ft",
		q,[this](auto m){fv_=m->data;}
	);
}

//destructor
~D(){
	if(w_.isOpened())
		w_.release();
	cv::destroyAllWindows();
}

private:

void plot(
	cv::Mat& d,std::deque<std::vector<double>>& h, int y, const std::string& t,double s){
		cv::rectangle(d,{0,y},{1279,y+250},{25,25,25},-1);
		cv::putText(d,t,{12,y+22},0,.55,{255,255,255},1);
		cv::Scalar c[6]={{0,0,255},{0,255,0},{255,0,0},{0,255,255},{255,0,255},{255,255,0}};
		for(int j=0;j<6;j++)
			for(size_t i=1;i<h.size();i++)
				if(h[i].size()>j&&h[i-1].size()>j)
					cv::line(d,
						{int((i-1)*1279/std::max<size_t>(1,h.size()-1)),y+125-int(h[i-1][j]*s)},
						{int(i*1279/std::max<size_t>(1,h.size()-1)),y+125-int(h[i][j]*s)},
						c[j],1
					);
				
}

void draw(const cam_pkg::msg::SynchronizedImages::SharedPtr&m){
	auto a=cv_bridge::toCvCopy(m->image1,m->image1.encoding)->image, b=cv_bridge::toCvCopy(m->image2,m->image2.encoding)->image;
	
	if (a.channels()==1)
		cv::cvtColor(a,a,cv::COLOR_GRAY2BGR);
	if (b.depth()!=CV_8U){
		double mn,mx;
		cv::minMaxLoc(b,&mn,&mx);
		b.convertTo(b,CV_8U,mx>mn?255/(mx-mn):1, mx>mn?-mn*255/(mx-mn):0);
	}
	if (b.channels()==1)
		cv::applyColorMap(b,b,cv::COLORMAP_TURBO);
	
	cv::resize(a,a,{640,360});
	cv::resize(b,b,{640,360});
	cv::Mat d(860,1280,CV_8UC3,{0,0,0});
	a.copyTo(d({0,0,640,360}));
	b.copyTo(d({640,0,640,360}));
	cv::putText(d,m->source+": "+m->image1_name+" | "+m->image2_name,{10,345},0,.55,{255,255,255},1);
	if(gv_.size()>=6&&rv_.size()>=6){
		std::vector<double>x(6);
		for(int i=0;i<6;i++)
			x[i]=std::remainder(gv_[i]-rv_[i],2*M_PI);
		jh_.push_back(x);
	}
	
	if(fv_.size()>=6)
		fh_.push_back(fv_);
	
	while(jh_.size()>hist_)
		jh_.pop_front();
	
	while(fh_.size()>hist_)
		fh_.pop_front();
	
	plot(d,jh_,360,"Wrapped GELLO - UR joint error [rad]",45);
	plot(d,fh_,610,"UR force / torque [N, N m]",8);
	if (!w_.isOpened()){
		std::filesystem::create_directories(std::filesystem::path(out_).parent_path());
		w_.open(out_,cv::VideoWriter::fourcc('m','p','4','v'),fps_,d.size());
	}
	
	if (w_.isOpened())
		w_.write(d);
	
	cv::imshow("Data collection dashboard",d);
	cv::waitKey(1);
}
 
//class variables
std::string out_;
int fps_,hist_;
cv::VideoWriter w_;
std::vector<double> gv_,rv_,fv_;
std::deque<std::vector<double>> jh_,fh_;
rclcpp::Subscription<cam_pkg::msg::SynchronizedImages>::SharedPtr p_;
rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr g_,f_;
rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr r_;

};//dashboard class

int main(int argc,char**argv){
	rclcpp::init(argc,argv);
	rclcpp::spin(std::make_shared<D>());
	rclcpp::shutdown();
}
