// Simulator actuator-side deadman. Protects against both controller and gate process death.
#include <gz/sim/System.hh>
#include <gz/plugin/Register.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/twist.pb.h>
#include <chrono>
#include <mutex>
#include <cmath>
class CommandWatchdog: public gz::sim::System, public gz::sim::ISystemConfigure, public gz::sim::ISystemPreUpdate {
 gz::transport::Node node;
 gz::transport::Node::Publisher out;
 std::mutex mutex;
 gz::msgs::Twist command;
 std::chrono::steady_clock::time_point received{};
 public:
 void Configure(const gz::sim::Entity &, const std::shared_ptr<const sdf::Element> &,gz::sim::EntityComponentManager &,gz::sim::EventManager &) override {
  out=node.Advertise<gz::msgs::Twist>("/cmd_vel");
  node.Subscribe("/fusion/leased_twist",&CommandWatchdog::Receive,this);
 }
 void Receive(const gz::msgs::Twist &msg) {
  std::lock_guard<std::mutex> lock(mutex);
  if(!std::isfinite(msg.linear().x()) || !std::isfinite(msg.angular().z()) || std::abs(msg.linear().x())>.151 || std::abs(msg.angular().z())>1.001) {command.Clear();received={};return;}
  command=msg;received=std::chrono::steady_clock::now();
 }
 void PreUpdate(const gz::sim::UpdateInfo &,gz::sim::EntityComponentManager &) override {
  gz::msgs::Twist msg;
  {std::lock_guard<std::mutex> lock(mutex);
   if(std::chrono::steady_clock::now()-received < std::chrono::milliseconds(180))msg=command;
  }
  out.Publish(msg);
 }
};
GZ_ADD_PLUGIN(CommandWatchdog,gz::sim::System,gz::sim::ISystemConfigure,gz::sim::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(CommandWatchdog,"CommandWatchdog")
