import rclpy
from rclpy.node import Node
from example_interfaces.srv import SetBool


class ClientNode(Node):

    def __init__(self):
        super().__init__('client_node')

        self.client = self.create_client(
            SetBool,
            'rover_status'
        )

        while not self.client.wait_for_service(
            timeout_sec=1.0
        ):
            self.get_logger().info(
                'Waiting for rover_status service...'
            )

    def send_request(self):

        request = SetBool.Request()

        request.data = True

        future = self.client.call_async(
            request
        )

        rclpy.spin_until_future_complete(
            self,
            future
        )

        response = future.result()

        self.get_logger().info(
            f'Server response: {response.message}'
        )


def main(args=None):

    rclpy.init(args=args)

    node = ClientNode()

    node.send_request()

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()
