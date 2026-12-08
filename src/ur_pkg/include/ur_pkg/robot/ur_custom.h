#ifndef UR_CUSTOM_H
#define UR_CUSTOM_H

#include "ur_pkg/common_include.h"

class URCustom {
private:
    const double pi = 3.14159265358979323846;
    //UR geometric params
    // https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/
    /**
    * DH-params
    * cv::Mat T_n2n+1 = (cv::Mat_<double>(4, 4) <<
    *    cos(theta), -sin(theta)*cos(alpha), sin(theta)*sin(alpha), a*cos(theta),
    *    sin(theta),cos(theta)*cos(alpha), -cos(theta)*sin(alpha), a*sin(theta),
    *    0.0, sin(alpha), cos(alpha), d,
    *    0.0, 0.0, 0.0, 1);
    */

    //matrix size definition
    const int row = 4;
    const int col = 4;

    //for pseudo-inverse jacobian
    const double _det_compensate = 2.0e-2;//UR5e : 2.0e-2, UR10e : 6.0e-2 increase considering the link length.
    const double _det_min = 1.8e-2;//UR5e : 1.8e-2, UR10e : 5.8e-2
    const double _K_det = 0.1;//(0.52)^6=0.02, (0.68)^(6)=0.1. default : 0.68

public:
	//Classes containing fixed-size vectorizable Eigen members often require:
	//Eigen uses SIMD (Single Instruction, Multiple Data)/vectorized instructions for fixed-size matrices when possible.
	//These often require aligned memory.
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    //Imperial :: UR10e Amigo kinematics.
    Eigen::Matrix4d _T_world_to_base = (Eigen::Matrix4d() <<
         9.99994375e-01, 3.25034125e-03, -1.40389050e-04, -2.63213750e-06,
        -3.24975125e-03, 9.99986875e-01, 3.89701625e-03, -2.52396375e-03,
         1.52909712e-04, -3.89673125e-03, 9.99992250e-01, 8.73835250e-04,
         0.0,             0.0,             0.0,             1.0
    ).finished();

    //Eigen::Matrix4d _T_world_to_base = (Eigen::Matrix4d() <<
    // 1.00000000e+00, -3.04896625e-04, -5.87604625e-04,  3.39254525e-05,
    // 3.05558250e-04,  9.99999000e-01,  1.12658250e-03, -1.07208625e-03,
    // 5.87261125e-04, -1.12675750e-03,  9.99999000e-01, -3.85553250e-04,
    // 0,               0,               0,               1
    //).finished(); // This matrix is for AMIGA

    //Eigen::Matrix4d _T_world_to_base = (Eigen::Matrix4d() <<
    //    9.99993000e-01,  2.21473487e-03, -2.62430500e-03,  1.88922125e-03,
    //   -2.20743537e-03,  9.99992750e-01,  2.80461250e-03, -2.77758875e-03,
    //    2.63036500e-03, -2.79957875e-03,  9.99992375e-01,  1.97334650e-04,
    //    0,               0,               0,               1
    //
    //).finished();//THIS matrix is for AMIGO.
    
    //rotation angle [rad]
    double alpha1 = (pi / 2);
    double alpha2 = 0;
    double alpha3 = 0;
    double alpha4 = (pi / 2);
    double alpha5 = -(pi / 2);
    double alpha6 = 0; //nothing
    //link distance [m]
    double a1 = 0;
    double a2 = -0.4250;//UR5e : -0.4250, UR10e : -0.6127
    double a3 = -0.3922;//UR5e : -0.3922, UR10e : -0.57155
    double a4 = 0;
    double a5 = 0;
    double a6 = 0; //none
    //joint distance
    double d1 = 0.1625;//UR5e : 0.1625, UR10e : 0.1807
    double d2 = 0;
    double d3 = 0;
    double d4 = 0.1333;//UR5e : 0.1333 , UR10e : 0.17415,
    double d5 = 0.0997;//UR5e : 0.0997, UR10e : 0.11985
    double d6 = 0.0996;//UR5e : 0.0996, UR10e : 0.11655

    Eigen::Matrix4d T01, T12, T23, T34, T45, T56; //homogeneous matrix
    Eigen::Matrix4d T02, T03, T04, T05, T06; //homogeneous matrix
    Eigen::Matrix<double, 3, 6> JA;//(3,6). Matrix for z-axis of joint (i-1) to calculate Jacobian matrix.
    Eigen::VectorXd pose1, pose2, pose3, pose4, pose5, pose6; //each joint pose
    Eigen::MatrixXd J01, J02, J03, J04, J05, J;//Jacobian matrix

    URCustom(const Eigen::Vector3d& trans = Eigen::Vector3d(0, 0, 0),
             const Eigen::Vector3d& rot = Eigen::Vector3d(0, 0, 0)) {
        //std::cout << "construct UR class" << std::endl;

        // Construct transformation matrix from world to base using trans and rot
        // rot: intrinsic XYZ Tait-Bryan angles (roll, pitch, yaw)

        // Build rotation matrices
        double cx = cos(rot[0]), sx = sin(rot[0]);
        double cy = cos(rot[1]), sy = sin(rot[1]);
        double cz = cos(rot[2]), sz = sin(rot[2]);

        // X rotation
        Eigen::Matrix3d Rx;
        Rx <<
            1, 0, 0,
            0, cx, -sx,
            0, sx, cx;

        // Y rotation
        Eigen::Matrix3d Ry;
        Ry <<
            cy, 0, sy,
            0, 1, 0,
            -sy, 0, cy;

        // Z rotation
        Eigen::Matrix3d Rz;
        Rz <<
            cz, -sz, 0,
            sz,  cz, 0,
            0,   0,  1;

        // Total rotation: R = Rz * Ry * Rx  (intrinsic XYZ/Tait-Bryan)
        Eigen::Matrix3d R = Rz * Ry * Rx;

        //In real-world we consider the robot's base frame world one.
        // Fill up the 4x4 homogeneous transformation matrix
        //_T_world_to_base = Eigen::Matrix4d::Identity();
        //_T_world_to_base.block<3,3>(0,0) = R;
        //_T_world_to_base(0,3) = trans[0];
        //_T_world_to_base(1,3) = trans[1];
        //_T_world_to_base(2,3) = trans[2];
    };

    //== To clone() ==
    virtual ~URCustom() = default;
    virtual std::unique_ptr<URCustom> clone() const {
        return std::make_unique<URCustom>(*this);
    }

    URCustom(const URCustom&) = default;
    URCustom& operator=(const URCustom&) = default;
    //================

    //calculate transformation matrix. theta [rad]
    void mat01(double& theta1);
    void mat12(double& theta2);
    void mat23(double& theta3);
    void mat34(double& theta4);
    void mat45(double& theta5);
    void mat56(double& theta6);
    //calculate all homogeneous matrix
    void mat(const Eigen::VectorXd& joints);

    //calculate pose of each joint, joints : [base,shoulder,elbow,wrist1,wrist2,wrist3]
    void cal_pose1(const Eigen::VectorXd& joints, bool bool_mat = true);
    void cal_pose2(const Eigen::VectorXd& joints, bool bool_mat = true);
    void cal_pose3(const Eigen::VectorXd& joints, bool bool_mat = true);
    void cal_pose4(const Eigen::VectorXd& joints, bool bool_mat = true);
    void cal_pose5(const Eigen::VectorXd& joints, bool bool_mat = true);
    void cal_pose6(const Eigen::VectorXd& joints, bool bool_mat = true);
    void cal_poseAll(const Eigen::VectorXd& joints);

    Eigen::MatrixXd cal_jacobian_column(const int col);
    void cal_jacobian(const Eigen::VectorXd& joints);

    Eigen::MatrixXd makePartialJacobian(const Eigen::VectorXd& joints, int i0, int ie);
    Eigen::Matrix4d selectT(int idx);

    double determinant(const Eigen::MatrixXd& j);

    Eigen::VectorXd compute_velocity(const Eigen::VectorXd& joints_robot, const Eigen::VectorXd& qdot);
    void invJacobian(const Eigen::MatrixXd& J, Eigen::MatrixXd& invJ);
    double funcC(const double& c, const int& n_joint);

};

#endif