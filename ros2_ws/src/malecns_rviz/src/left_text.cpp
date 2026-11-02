#include <memory>
#include <OgreSceneManager.h>
#include <OgreSceneNode.h>
#include <rviz_common/ros_topic_display.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/frame_manager_iface.hpp>
#include <rviz_rendering/objects/movable_text.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <pluginlib/class_list_macros.hpp>

namespace malecns_rviz {
class LeftAlignedText : public rviz_common::RosTopicDisplay<visualization_msgs::msg::MarkerArray> {
public:
  ~LeftAlignedText() override { clear(); }
  void reset() override { RosTopicDisplay::reset(); clear(); }
protected:
  void clear() {
    if (text_) { scene_node_->detachObject(text_.get()); text_.reset(); }
  }
  void processMessage(visualization_msgs::msg::MarkerArray::ConstSharedPtr msg) override {
    if (msg->markers.empty()) return;
    const auto &m = msg->markers.front();
    if (m.action == m.DELETE || m.action == m.DELETEALL) { clear(); return; }
    Ogre::Vector3 position;
    Ogre::Quaternion orientation;
    if (!context_->getFrameManager()->transform(m.header, m.pose, position, orientation)) {
      clear(); return;
    }
    if (!text_) {
      text_ = std::make_unique<rviz_rendering::MovableText>(m.text);
      scene_node_->attachObject(text_.get());
    }
    text_->setCaption(m.text);
    text_->setCharacterHeight(m.scale.z);
    text_->setColor(Ogre::ColourValue(m.color.r, m.color.g, m.color.b, m.color.a));
    text_->setTextAlignment(rviz_rendering::MovableText::H_LEFT, rviz_rendering::MovableText::V_CENTER);
    scene_node_->setPosition(position);
  }
  std::unique_ptr<rviz_rendering::MovableText> text_;
};
}
PLUGINLIB_EXPORT_CLASS(malecns_rviz::LeftAlignedText, rviz_common::Display)
