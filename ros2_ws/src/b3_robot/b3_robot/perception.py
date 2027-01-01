"""Consume detector output through a user-private Unix socket, never open video0."""
import os
import json
import socket
import time
from pathlib import Path
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool

class Perception(Node):
    def __init__(self):
        super().__init__('b3_perception')
        self.out=self.create_publisher(String,'/b3/detections',1)
        self.live=self.create_publisher(Bool,'/b3/vision_online',1)
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.path=Path(os.environ['B3_RUNTIME'])/'vision.sock'
        if self.path.is_socket():self.path.unlink()
        self.sock.bind(str(self.path))
        self.last=0
        self.create_timer(.03,self.read)
        self.create_timer(.25,self.health)

    def health(self):
        self.live.publish(Bool(data=time.monotonic()-self.last<.5 and self.last>0))

    def read(self):
        packet=None
        for _ in range(32):
            try:packet=self.sock.recv(65536)
            except BlockingIOError:break
        if packet:
            try:
                data=json.loads(packet)
                stamp=float(data['stamp'])
                if not self.last<stamp<=time.monotonic() or time.monotonic()-stamp>.35:return
                if not isinstance(data['boxes'],list):return
                self.last=stamp
                self.out.publish(String(data=packet.decode()))
            except (ValueError,TypeError,KeyError,UnicodeError):return

def main():
    rclpy.init()
    node=Perception()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.sock.close()
        node.path.unlink(missing_ok=True)
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
