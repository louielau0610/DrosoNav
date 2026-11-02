"""Opt-in same-payload command envelope. The physical Twist channel is preserved."""
from geometry_msgs.msg import TwistStamped
class AuditPublisher:
 def __init__(self,node,publisher):
  self.node=node;self.publisher=publisher;self.seq=0
  self.audit=node.create_publisher(TwistStamped,'/research/command_stamped',1000)
 def publish(self,msg):
  self.seq+=1;packet=TwistStamped();packet.header.stamp=self.node.get_clock().now().to_msg();packet.header.frame_id=str(self.seq);packet.twist=msg
  self.audit.publish(packet);self.publisher.publish(msg)
