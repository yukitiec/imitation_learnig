#include "ur_pkg/robot/ur_custom.h"

namespace {
	//Eigen version of Rodrigues formula to convert rotation matrix to rotation vector.
	Eigen::Vector3d rotationMatrixToRotationVector(const Eigen::Matrix3d& R) {
		Eigen::AngleAxisd angle_axis(R);
		return angle_axis.axis() * angle_axis.angle();
	}
}

//DH parameter based FK formulation.
void URCustom::mat01(double& theta1) {
    double c1 = cos(theta1);
    double s1 = sin(theta1);

    T01 <<
        c1, 0.0,  s1, 0.0,
        s1, 0.0, -c1, 0.0,
        0.0, 1.0, 0.0, d1,
        0.0, 0.0, 0.0, 1.0;

    T01 = _T_world_to_base * T01;
}

void URCustom::mat12(double& theta2) {
    double c2 = cos(theta2);
    double s2 = sin(theta2);

    T12 <<
        c2, -s2, 0.0, a2 * c2,
        s2,  c2, 0.0, a2 * s2,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0;
}

void URCustom::mat23(double& theta3) {
    double c3 = cos(theta3);
    double s3 = sin(theta3);

    T23 <<
        c3, -s3, 0.0, a3 * c3,
        s3,  c3, 0.0, a3 * s3,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0;
}

void URCustom::mat34(double& theta4) {
    double c4 = cos(theta4);
    double s4 = sin(theta4);

    T34 <<
        c4, 0.0,  s4, 0.0,
        s4, 0.0, -c4, 0.0,
        0.0, 1.0,  0.0, d4,
        0.0, 0.0,  0.0, 1.0;
}

void URCustom::mat45(double& theta5) {
    double c5 = cos(theta5);
    double s5 = sin(theta5);

    T45 <<
        c5, 0.0, -s5, 0.0,
        s5, 0.0,  c5, 0.0,
        0.0, -1.0, 0.0, d5,
        0.0, 0.0,  0.0, 1.0;
}

void URCustom::mat56(double& theta6) {
    double c6 = cos(theta6);
    double s6 = sin(theta6);

    T56 <<
        c6,  -s6, 0.0, 0.0,
        s6,   c6, 0.0, 0.0,
        0.0, 0.0, 1.0, d6,
        0.0, 0.0, 0.0, 1.0;
}

void URCustom::mat(const Eigen::VectorXd& joints) {
    /**
    * calculate all joints homogeneous matrix
    * Expects `joints` as an Eigen column vector of joint angles (size 6).
    */
    double theta1 = joints(0);
    double theta2 = joints(1);
    double theta3 = joints(2);
    double theta4 = joints(3);
    double theta5 = joints(4);
    double theta6 = joints(5);

    mat01(theta1);
    mat12(theta2);
    mat23(theta3);
    mat34(theta4);
    mat45(theta5);
    mat56(theta6);
}

void URCustom::cal_pose1(const Eigen::VectorXd& joints, bool bool_mat) {
    /**
    * base pose
    */
    if (bool_mat)
        mat(joints);//T01

    Eigen::Matrix3d R1 = T01.block<3,3>(0, 0);//rotation matrix
    //convert rotation matrix to rotation vecctor
    Eigen::Vector3d n1 = rotationMatrixToRotationVector(R1);
    double px = T01(0, 3);
    double py = T01(1, 3);
    double pz = T01(2, 3);
    double nx = n1(0);
    double ny = n1(1);
    double nz = n1(2);
    //if (std::abs(n1.norm() - pi) < 1.0e-1 and nx < 0 and ny < 0 and nz < 0) {
    //    nx = -nx; ny = -ny; nz = -nz;
    //}
    pose1.resize(6);
    pose1 << px, py, pz, nx, ny, nz;
}

void URCustom::cal_pose2(const Eigen::VectorXd& joints, bool bool_mat) {
    /**
    * shoulder pose
    */
    if (bool_mat)
        mat(joints);

    // Method 1: Using matrix multiplication
    T02 = T01 * T12;
    //cv::multiply(T01, T12, T02); //cv::multiply is element-wise multiplication
    Eigen::Matrix3d R2 = T02.block<3,3>(0, 0);//rotation matrix
    //convert rotation matrix to rotation vecctor
    Eigen::Vector3d n2 = rotationMatrixToRotationVector(R2);
    double px = T02(0, 3);
    double py = T02(1, 3);
    double pz = T02(2, 3);
    double nx = n2(0);
    double ny = n2(1);
    double nz = n2(2);
    //if (std::abs(n2.norm() - pi) < 1.0e-1 and nx < 0 and ny < 0 and nz < 0) {
    //    nx = -nx; ny = -ny; nz = -nz;
    //}
    pose2.resize(6);
    pose2 << px, py, pz, nx, ny, nz;
}

void URCustom::cal_pose3(const Eigen::VectorXd& joints, bool bool_mat) {
    /**
    * elbow pose
    */
    if (bool_mat)
        mat(joints);

    // Method 1: Using matrix multiplication
    T03 = T01 * T12 * T23;
    Eigen::Matrix3d R3 = T03.block<3,3>(0, 0);//rotation matrix
    //convert rotation matrix to rotation vecctor
    Eigen::Vector3d n3 = rotationMatrixToRotationVector(R3);
    double px = T03(0, 3);
    double py = T03(1, 3);
    double pz = T03(2, 3);
    double nx = n3(0);
    double ny = n3(1);
    double nz = n3(2);
    //if (std::abs(n3.norm() - pi) < 1.0e-1 and nx < 0 and ny < 0 and nz < 0) {
    //    nx = -nx; ny = -ny; nz = -nz;
    //}
    pose3.resize(6);
    pose3 << px, py, pz, nx, ny, nz;
}

void URCustom::cal_pose4(const Eigen::VectorXd& joints, bool bool_mat) {
    /**
    * wrist1
    */
    if (bool_mat)
        mat(joints);

    // Method 1: Using matrix multiplication
    T04 = T01 * T12 * T23 * T34;
    Eigen::Matrix3d R4 = T04.block<3,3>(0, 0);//rotation matrix
    //convert rotation matrix to rotation vecctor
    Eigen::Vector3d n4 = rotationMatrixToRotationVector(R4);
    double px = T04(0, 3);
    double py = T04(1, 3);
    double pz = T04(2, 3);
    double nx = n4(0);
    double ny = n4(1);
    double nz = n4(2);
    //if (std::abs(n4.norm() - pi) < 1.0e-1 and nx < 0 and ny < 0 and nz < 0) {
    //    nx = -nx; ny = -ny; nz = -nz;
    //}
    pose4.resize(6);
    pose4 << px, py, pz, nx, ny, nz;
}

void URCustom::cal_pose5(const Eigen::VectorXd& joints, bool bool_mat) {
    /**
    * wrist2
    */
    if (bool_mat)
        mat(joints);

    // Method 1: Using matrix multiplication
    T05 = T01 * T12 * T23 * T34 * T45;
    Eigen::Matrix3d R5 = T05.block<3,3>(0, 0);//rotation matrix
    //convert rotation matrix to rotation vecctor
    Eigen::Vector3d n5 = rotationMatrixToRotationVector(R5);
    double px = T05(0, 3);
    double py = T05(1, 3);
    double pz = T05(2, 3);
    double nx = n5(0);
    double ny = n5(1);
    double nz = n5(2);
    //if (std::abs(n5.norm() - pi) < 1.0e-1 and nx < 0 and ny < 0 and nz < 0) {
    //    nx = -nx; ny = -ny; nz = -nz;
    //}
    pose5.resize(6);
    pose5 << px, py, pz, nx, ny, nz;
}

void URCustom::cal_pose6(const Eigen::VectorXd& joints, bool bool_mat) {
    /**
    * end effector
    */
    if (bool_mat)
        mat(joints);

    // Method 1: Using matrix multiplication
    T06 = T01 * T12 * T23 * T34 * T45 * T56;
    Eigen::Matrix3d R6 = T06.block<3,3>(0, 0);//rotation matrix
    //std::cout << "matrix=" << T06 << std::endl;
    //convert rotation matrix to rotation vecctor
    Eigen::Vector3d n6 = rotationMatrixToRotationVector(R6);//rotation vector
    double px = T06(0, 3);
    double py = T06(1, 3);
    double pz = T06(2, 3);
    double nx = n6(0);
    double ny = n6(1);
    double nz = n6(2);
    //if (std::abs(n6.norm()-pi) < 1.0e-1 and nx < 0 and ny < 0 and nz < 0) {
    //    nx = -nx; ny = -ny; nz = -nz;
    //}
    pose6.resize(6);
    pose6 << px, py, pz, nx, ny, nz;
}

void URCustom::cal_poseAll(const Eigen::VectorXd& joints) {
    /**
    * all joints pose
    */
    mat(joints);
    //calculate all positions
    cal_pose1(joints, false);
    cal_pose2(joints, false);
    cal_pose3(joints, false);
    cal_pose4(joints, false);
    cal_pose5(joints, false);
    cal_pose6(joints, false);
}

/*
 * Updated implementation as per clarification:
 * The matrix JA is a "helper" array that caches the z-axis of each joint in the base frame.
 * This is useful and correct, provided it is populated using the rotation columns of each T_{i-1}.
 * 
 * The cross product for the Jacobian should use:
 *   - z_{i-1}: either the third column of T_{i-1}, or, if available, column i-1 of JA (if JA is up-to-date)
 *   - o_{i-1}: the translation part of T_{i-1}
 *   - o_n: the translation part of T06 (ee)
 * 
 * So, JA should be built using the rotation columns, not by writing out axis directions by hand!
**/
Eigen::MatrixXd URCustom::cal_jacobian_column(const int col)
{
    if (col < 1 || col > 6)
        throw std::out_of_range("col must be in [1,6]");

    Eigen::Matrix4d T_i_1 = selectT(col - 1);

    Eigen::Vector3d o_i_1 = T_i_1.block<3,1>(0,3);
    Eigen::Vector3d o_eef = T06.block<3,1>(0,3);

    Eigen::Vector3d r = o_eef - o_i_1;

    Eigen::Vector3d z = JA.col(col - 1);

    Eigen::Vector3d Jv = z.cross(r);

    Eigen::Matrix<double, 6, 1> J_col;
    J_col << Jv, z;

    return J_col;
}

void URCustom::cal_jacobian(const Eigen::VectorXd& joints)
{
    cal_poseAll(joints);

    for (int i = 0; i < 6; ++i) {
        Eigen::Matrix4d T = selectT(i);
        JA.col(i) = T.block<3,1>(0,2); // z-axis
    }

    J = Eigen::MatrixXd::Zero(6, 6);

    for (int j = 0; j < 6; ++j) {
        J.col(j) = cal_jacobian_column(j + 1);
    }
}

Eigen::MatrixXd URCustom::makePartialJacobian(const Eigen::VectorXd& joints, int i0, int ie) {
    /**
    * @brief Calculate Jacobian matrix (6xN) for joint chain from i0+1 to ie, all expressed in the frame of joint i0.
    * @param[in] joints  Joint angles {base,shoulder,elbow,wrist1,wrist2,wrist3}
    * @param[in] i0      Base joint index (origin frame of Jacobian)
    * @param[in] ie      End joint index (end-effector)
    * @return Jacobian matrix (columns are for joints {i0+1,..., ie}, all wrt frame of joint i0)
    *
    * NOTE:
    *   Your idea is correct _if_ you want the Jacobian expressed in the i0-th joint's local frame:
    *   - All origins and axes must be transformed into this base (i0) frame!
    *   - So you need to express each joint and the end-effector in the i0 frame:
    *        T_i0_inv * T_j
    *   where T_i0_inv is the inverse transform from world (or robot base) to frame i0.
    *   This is what your code does.
    *   This Jacobian is correct for calculating velocities in the local i0 frame, or for use in local control in that frame.
    *   But be careful! If you want world-frame Cartesian velocities (when you have an extra world-to-base transform),
    *   you must again rotate the velocities to world, or always formulate everything in the world frame.
    */
    cal_poseAll(joints);//initialize robot's pose.

    // Step 1: Compute local transforms T_i0^j = (T_i0)^-1 * T_j for each j in [i0, ie]
    // These are all poses of joint j with respect to base joint i0's frame.
    std::vector<Eigen::Matrix4d> T_list_in_i0(ie - i0 + 1);
    Eigen::Matrix4d T_i0 = selectT(i0);
    Eigen::Matrix4d T_i0_inv = T_i0.inverse();

    for (int i = i0; i <= ie; ++i) {
        T_list_in_i0[i - i0] = T_i0_inv * selectT(i);
    }

    // Step 2: Build geometric Jacobian using these local poses (all expressed in i0 frame)
    Eigen::MatrixXd J_return = Eigen::MatrixXd::Zero(6, ie - i0);
    const int index_ee = ie - i0;

    for (int i = 1; i < static_cast<int>(T_list_in_i0.size()); ++i) {
        Eigen::Matrix4d T_i_1 = T_list_in_i0[i - 1];
        Eigen::Matrix4d T_ee = T_list_in_i0[index_ee];

        // Origin of joint (i-1) in base (i0) frame
        Eigen::Vector3d o_i_1 = T_i_1.block<3,1>(0,3);
        // Origin of end-effector in base (i0) frame
        Eigen::Vector3d o_eef = T_ee.block<3,1>(0,3);
        // Vector from (i-1) origin to ee, all in i0 frame
        Eigen::Vector3d r = o_eef - o_i_1;

        // z-axis of joint (i-1) in i0 frame
        Eigen::Vector3d z = T_i_1.block<3,1>(0,2);

        Eigen::Vector3d Jv = z.cross(r);
        Eigen::Matrix<double, 6, 1> J_col;
        J_col << Jv(0), Jv(1), Jv(2), z(0), z(1), z(2);

        J_return.col(i - 1) = J_col;
    }

    return J_return;
}

Eigen::Matrix4d URCustom::selectT(int idx) {
    Eigen::Matrix4d T_return = Eigen::Matrix4d::Identity();

    if (idx <= 0)
        T_return = _T_world_to_base;
    else if (idx == 1)//base
        T_return = T01;
    else if (idx == 2)//shoulder
        T_return = T02;
    else if (idx == 3)//elbow
        T_return = T03;
    else if (idx == 4)//wrist1
        T_return = T04;
    else if (idx == 5)//wrist2
        T_return = T05;
    else if (idx == 6)//wrist3
        T_return = T06;

    return T_return;
}

double URCustom::determinant(const Eigen::MatrixXd& j) {
    /**
    * @brief calculate determinant (j*j^T)^(0.5)
    */
    //if (j.rows() == j.cols())
    //    return j.determinant();
    Eigen::MatrixXd jT = j.transpose();  // Compute J^T
    Eigen::MatrixXd jtj = jT * j;        // Compute J^T * J
    //std::cout << "jtj=" << jtj << std::endl;
    double det = std::sqrt(jtj.determinant());
    //std::cout << "det=" << det << std::endl;
    return det;
}

Eigen::VectorXd URCustom::compute_velocity(const Eigen::VectorXd& joints_robot, const Eigen::VectorXd& qdot) {
    // when ignore obstacles, consider only eef motion.
    Eigen::VectorXd joints_copy = joints_robot;
    Eigen::MatrixXd J = makePartialJacobian(joints_copy, 0, 6);
    Eigen::VectorXd vel_cartesian = J * qdot;
    return vel_cartesian;
}

void URCustom::invJacobian(const Eigen::MatrixXd& J, Eigen::MatrixXd& invJ) {
    /**
     * @brief Calculate (damped) inverse or pseudoinverse of Jacobian matrix
     * @param[in]  J    Jacobian matrix (size: rows x n_joint)
     * @param[out] invJ Inverse or pseudoinverse of J
     */

    const int rows = static_cast<int>(J.rows());      // e.g., 6 (task space dimension)
    const int n_joint = static_cast<int>(J.cols());   // number of joints

    // J^T
    Eigen::MatrixXd JT = J.transpose();               // size: n_joint x rows

    // J^T * J (n_joint x n_joint)
    Eigen::MatrixXd JtJ = JT * J;                     // size: n_joint x n_joint

    // Determinant-related scalar for damping
    const double c = std::sqrt(JtJ.determinant());
    //std::cout << "JTJ=" << c << std::endl;
    const double lambda_base = funcC(c, n_joint);
    const double det_compensate = std::pow(_det_compensate, (n_joint / 6.0));

    // If well-conditioned: use plain inverse (or pseudo-inverse if rectangular)
    if (c > det_compensate) {
        // Well-conditioned region: no extra damping
        // For non-square J, compute pseudo-inverse J^+ = (J^T J)^{-1} J^T.
        if (rows == n_joint) {
            // Square Jacobian: regular inverse
            invJ = J.completeOrthogonalDecomposition().pseudoInverse();
        }
        else {
            Eigen::MatrixXd JtJ_inv = JtJ.completeOrthogonalDecomposition().pseudoInverse();
            invJ = JtJ_inv * JT;                      // (n_joint x rows)
        }
        return;//finish
    }

    // Near-singular region: use damped least squares
    const double lambda = lambda_base;

    // A = J^T J + λ I  (size: n_joint x n_joint)
    Eigen::MatrixXd A = JtJ + lambda * Eigen::MatrixXd::Identity(n_joint, n_joint);

    Eigen::MatrixXd A_inv = A.completeOrthogonalDecomposition().pseudoInverse();

    // Pseudoinverse with damping: J^+ = A^{-1} J^T  => (n_joint x rows)
    invJ = A_inv * JT;
}

double URCustom::funcC(const double& c, const int& n_joint) {
    /**
    * @brief adjust determinant, c, for deviating from singular points
    * @param[in] c determinang (det(JJT))^(0.5)
    */

    double factor = (static_cast<double>(n_joint) / 6.0);
    double threshold_max = std::pow(_det_compensate, factor);
    double threshold_min = std::pow(_det_min, factor);

    if (c <= threshold_max && c >= threshold_min)
        return _K_det * cos((pi / 2.0) * ((c - threshold_min) / (threshold_max - threshold_min)));
    else if (c < threshold_min)
        return _K_det;
    else
        return 0.0;
}