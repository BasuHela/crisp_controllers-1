#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <crisp_controllers/torque_feedback_controller.hpp>
#include <hardware_interface/loaned_command_interface.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <rclcpp/rclcpp.hpp>

using namespace std::chrono_literals;

namespace {

constexpr int kNumJoints = 7;
constexpr char kJointSourceTopic[] = "test_target_joint";
constexpr double kFeedbackGain = 0.6;

/// Seven revolute joints that turn alternately about z and y, with a tool at the end.
std::string make_urdf() {
  std::ostringstream urdf;
  urdf << "<robot name='arm'><link name='base'/>";
  for (int i = 1; i <= kNumJoints; ++i) {
    urdf << "<link name='link" << i << "'><inertial><origin xyz='0.01 0.02 0.1'/><mass value='"
         << 4.0 - 0.5 * i << "'/><inertia ixx='0.03' iyy='0.02' izz='0.01' ixy='0' ixz='0' "
         << "iyz='0'/></inertial></link><joint name='joint" << i
         << "' type='revolute'><parent link='" << (i == 1 ? "base" : "link" + std::to_string(i - 1))
         << "'/><child link='link" << i << "'/><origin xyz='0.03 0 0.2'/><axis xyz='"
         << (i % 2 == 1 ? "0 0 1" : "0 1 0")
         << "'/><limit lower='-3' upper='3' effort='100' velocity='3'/></joint>";
  }
  urdf << "<link name='tool'/><joint name='tool_joint' type='fixed'><parent link='link7'/>"
       << "<child link='tool'/><origin xyz='0 0 0.1' rpy='0.3 0.2 0.1'/></joint></robot>";
  return urdf.str();
}

class TorqueFeedbackControllerTest : public testing::Test {
protected:
  // The tests publish joint torques and a robot description, which must never reach a real robot.
  // Use a ROS domain of their own, whatever ROS_DOMAIN_ID is set to, and a topic for the tests.
  static void SetUpTestSuite() {
    rclcpp::InitOptions options;
    options.set_domain_id(99);
    rclcpp::init(0, nullptr, options);
  }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  void SetUp() override {
    pinocchio::urdf::buildModelFromXML(make_urdf(), model_);
    q_.resize(kNumJoints);
    q_ << 0.2, 0.5, -0.3, 0.9, 0.4, 0.7, -0.2;

    // The controller asks this node for the robot description.
    description_node_ = std::make_shared<rclcpp::Node>("robot_state_publisher");
    description_node_->declare_parameter("robot_description", make_urdf());
    test_node_ = std::make_shared<rclcpp::Node>("test_node");
  }

  void TearDown() override {
    executor_.cancel();
    if (spinner_.joinable()) {
      spinner_.join();
    }
    controller_.reset();
  }

  void start_controller(std::vector<rclcpp::Parameter> parameters = {}) {
    std::vector<std::string> joints;
    for (int i = 1; i <= kNumJoints; ++i) {
      joints.push_back("joint" + std::to_string(i));
    }
    parameters.emplace_back("joints", joints);
    parameters.emplace_back("end_effector_frame", "tool");
    parameters.emplace_back("k_fb", kFeedbackGain);
    parameters.emplace_back("joint_source_topic", kJointSourceTopic);

    controller_ = std::make_unique<crisp_controllers::TorqueFeedbackController>();
    ASSERT_EQ(
      controller_->init(
        "torque_feedback_controller",
        make_urdf(),
        1000,
        "",
        rclcpp::NodeOptions()
          .allow_undeclared_parameters(true)
          .automatically_declare_parameters_from_overrides(true)
          .parameter_overrides(parameters)),
      controller_interface::return_type::OK);

    std::vector<hardware_interface::LoanedStateInterface> state_interfaces;
    for (const std::string & type : {"position", "velocity", "effort"}) {
      for (const auto & joint : joints) {
        states_.push_back(make_interface<hardware_interface::StateInterface>(joint, type));
        state_interfaces.emplace_back(states_.back(), nullptr);
      }
    }
    std::vector<hardware_interface::LoanedCommandInterface> command_interfaces;
    for (const auto & joint : joints) {
      commands_.push_back(make_interface<hardware_interface::CommandInterface>(joint, "effort"));
      command_interfaces.emplace_back(commands_.back(), nullptr);
    }
    set_positions(q_);
    controller_->assign_interfaces(std::move(command_interfaces), std::move(state_interfaces));

    executor_.add_node(description_node_);
    executor_.add_node(test_node_);
    executor_.add_node(controller_->get_node()->get_node_base_interface());
    spinner_ = std::thread([this]() { executor_.spin(); });

    ASSERT_EQ(controller_->configure().label(), "inactive");
    ASSERT_EQ(controller_->get_node()->activate().label(), "active");
  }

  void set_positions(const Eigen::VectorXd & q) {
    for (int i = 0; i < kNumJoints; ++i) {
      ASSERT_TRUE(states_[i]->set_value(q[i]));
    }
  }

  Eigen::VectorXd update() {
    EXPECT_EQ(
      controller_->update(rclcpp::Time(0), rclcpp::Duration(1ms)),
      controller_interface::return_type::OK);
    Eigen::VectorXd tau(kNumJoints);
    for (int i = 0; i < kNumJoints; ++i) {
      tau[i] = commands_[i]->get_optional().value();
    }
    return tau;
  }

  /// Jacobian of the tool in its own frame, computed without the controller.
  Eigen::MatrixXd tool_jacobian(const Eigen::VectorXd & q) const {
    pinocchio::Data data(model_);
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, kNumJoints);
    pinocchio::computeFrameJacobian(
      model_, data, q, model_.getFrameId("tool"), pinocchio::ReferenceFrame::LOCAL, J);
    return J;
  }

  template <typename Interface>
  static std::shared_ptr<Interface>
  make_interface(const std::string & joint, const std::string & type) {
    hardware_interface::InterfaceInfo info;
    info.name = type;
    auto interface =
      std::make_shared<Interface>(hardware_interface::InterfaceDescription(joint, info));
    EXPECT_TRUE(interface->set_value(0.0));
    return interface;
  }

  pinocchio::Model model_;
  Eigen::VectorXd q_;

  rclcpp::Node::SharedPtr description_node_;
  rclcpp::Node::SharedPtr test_node_;
  std::vector<std::shared_ptr<hardware_interface::StateInterface>> states_;
  std::vector<std::shared_ptr<hardware_interface::CommandInterface>> commands_;
  std::unique_ptr<crisp_controllers::TorqueFeedbackController> controller_;

  rclcpp::executors::MultiThreadedExecutor executor_;
  std::thread spinner_;
};

TEST_F(TorqueFeedbackControllerTest, CommandedWrenchMatchesAppliedWrench) {
  std::mutex mutex;
  Eigen::VectorXd published = Eigen::VectorXd::Zero(6);
  auto subscription = test_node_->create_subscription<geometry_msgs::msg::WrenchStamped>(
    "/torque_feedback_controller/commanded_wrench",
    10,
    [&](const geometry_msgs::msg::WrenchStamped & msg) {
      const std::lock_guard<std::mutex> lock(mutex);
      published << msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z, msg.wrench.torque.x,
        msg.wrench.torque.y, msg.wrench.torque.z;
    });
  auto publisher = test_node_->create_publisher<sensor_msgs::msg::JointState>(kJointSourceTopic, 1);

  start_controller();

  // A wrench on the tool shows up in the joints as J^T * wrench, and the controller answers with
  // -k_fb times these torques while the robot is at rest.
  Eigen::VectorXd external(6);
  external << 10.0, -5.0, 20.0, 1.0, 2.0, -1.5;
  const Eigen::VectorXd tau_external = tool_jacobian(q_).transpose() * external;
  sensor_msgs::msg::JointState msg;
  msg.effort.assign(tau_external.data(), tau_external.data() + kNumJoints);

  const Eigen::VectorXd expected = -kFeedbackGain * external;
  Eigen::VectorXd received = Eigen::VectorXd::Zero(6);
  Eigen::VectorXd tau;
  for (int i = 0; i < 200 && !received.isApprox(expected, 1e-3); ++i) {
    publisher->publish(msg);
    std::this_thread::sleep_for(10ms);
    tau = update();
    const std::lock_guard<std::mutex> lock(mutex);
    received = published;
  }

  EXPECT_TRUE(tau.isApprox(-kFeedbackGain * tau_external, 1e-6)) << tau.transpose();
  EXPECT_TRUE(received.isApprox(expected, 1e-3))
    << "published: " << received.transpose() << "\nexpected:  " << expected.transpose();
}

TEST_F(TorqueFeedbackControllerTest, DynamicProjectorDoesNotAccelerateTheTool) {
  start_controller({
    rclcpp::Parameter("nullspace.projector_type", "dynamic"),
    rclcpp::Parameter("nullspace.stiffness", 10.0),
    rclcpp::Parameter("nullspace.max_tau", 50.0),
  });

  // Moving away from the configuration at activation gives a pure nullspace torque.
  Eigen::VectorXd offset(kNumJoints);
  offset << 0.1, -0.2, 0.15, 0.1, -0.1, 0.2, 0.1;
  const Eigen::VectorXd q = q_ + offset;
  set_positions(q);
  const Eigen::VectorXd tau = update();

  pinocchio::Data data(model_);
  pinocchio::crba(model_, data, q);
  const Eigen::MatrixXd M = data.M.selfadjointView<Eigen::Upper>();
  const Eigen::VectorXd acceleration = tool_jacobian(q) * M.ldlt().solve(tau);

  EXPECT_GT(tau.norm(), 0.1);
  EXPECT_LT(acceleration.norm(), 1e-3) << "tool acceleration: " << acceleration.transpose();
}

}  // namespace

int main(int argc, char ** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
