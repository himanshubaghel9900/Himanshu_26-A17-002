import rclpy
from rclpy.node import Node
from example_interfaces.srv import SetBool


class ServerNode(Node):

    def __init__(self):
        super().__init__('server_node')

        self.server = self.create_service(
            SetBool,
            'rover_status',
            self.handle_request
        )

    def handle_request(self, request, response):

        if request.data:
            response.success = True
            response.message = 'Rover is READY'
        else:
            response.success = False
            response.message = 'Rover is STOPPED'

        self.get_logger().info(
            f'Request: {request.data} -> {response.message}'
        )

        return response


def main(args=None):

    rclpy.init(args=args)

    node = ServerNode()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
