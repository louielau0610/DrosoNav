// Read-only physics contact audit. Accumulate every physics step, publish at 100 Hz.
#include <gz/sim/System.hh>
#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Collision.hh>
#include <gz/sim/components/ContactSensorData.hh>
#include <gz/plugin/Register.hh>
#include <gz/transport/Node.hh>
#include <gz/msgs/contacts.pb.h>
#include <gz/msgs/uint32.pb.h>
#include <map>
#include <string>
#include <chrono>
class ContactAudit : public gz::sim::System, public gz::sim::ISystemPostUpdate {
 gz::transport::Node node;
 gz::transport::Node::Publisher pub=node.Advertise<gz::msgs::Contacts>("/contact_audit");
 gz::transport::Node::Publisher coverage=node.Advertise<gz::msgs::UInt32>("/contact_audit/coverage");
 std::map<std::string,gz::msgs::Contact> window;
 std::chrono::steady_clock::duration last{};
 unsigned minimum=999;
 public: void PostUpdate(const gz::sim::UpdateInfo &info,
                         const gz::sim::EntityComponentManager &ecm) override {
  if(info.paused)return;
  unsigned monitored=0;
  ecm.Each<gz::sim::components::Collision,gz::sim::components::ContactSensorData>(
   [&](const gz::sim::Entity &entity,const gz::sim::components::Collision*,
       const gz::sim::components::ContactSensorData* data)->bool {
    auto name=gz::sim::scopedName(entity,ecm,"::",false);
    if(name.find("car4wd::")==std::string::npos)return true;
    ++monitored;
    for(const auto &c:data->Data().contact()) {
     auto key=c.collision1().name()+"|"+c.collision2().name();
     if(window.find(key)==window.end())window[key]=c;
    }
    return true;
   });
  minimum=std::min(minimum,monitored);
  if(info.simTime-last < std::chrono::milliseconds(10))return;
  gz::msgs::Contacts message;
  auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(info.simTime).count();
  message.mutable_header()->mutable_stamp()->set_sec(ns/1000000000);
  message.mutable_header()->mutable_stamp()->set_nsec(ns%1000000000);
  for(const auto &item:window)message.add_contact()->CopyFrom(item.second);
  pub.Publish(message);
  gz::msgs::UInt32 count;count.set_data(minimum);coverage.Publish(count);
  window.clear();minimum=999;last=info.simTime;
 }
};
GZ_ADD_PLUGIN(ContactAudit,gz::sim::System,gz::sim::ISystemPostUpdate)
GZ_ADD_PLUGIN_ALIAS(ContactAudit,"ContactAudit")
